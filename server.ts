import express from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === "production";

const ttsAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

function pickPrebuiltVoice(gender?: string, preset?: string): string {
  if (gender === "male") {
    if (preset === "short_reel") return "Puck";
    if (preset === "news_anchor") return "Fenrir";
    return "Charon";
  }
  if (preset === "storyteller" || preset === "short_reel") return "Zephyr";
  return "Kore";
}

async function createApp() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      mode: "local-zero-api-key",
      ttsPreviewReady: Boolean(
        process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== "MY_GEMINI_API_KEY"
      ),
    });
  });

  app.get("/api/catalog", (_req, res) => {
    try {
      const assetsDir = path.resolve(__dirname, "public", "assets", "aistudio");
      const voicesManifest = JSON.parse(
        fs.readFileSync(path.join(assetsDir, "voices-manifest_0c1e0dff.json"), "utf-8")
      );
      const voicePresets = JSON.parse(
        fs.readFileSync(path.join(assetsDir, "voice_presets_d9d76a60.json"), "utf-8")
      );
      const sampleStoryboard = JSON.parse(
        fs.readFileSync(path.join(assetsDir, "sample_storyboard_e156eaf0.json"), "utf-8")
      );

      res.json({
        voicesManifest,
        voicePresets,
        sampleStoryboard,
      });
    } catch (error) {
      res.status(500).json({
        error: error instanceof Error ? error.message : "Failed to load unified catalog.",
      });
    }
  });

  app.post("/api/tts/listen", async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
      res.status(503).json({
        error: "Server speech preview key is not available in this environment.",
      });
      return;
    }

    const { text, gender, preset, style } = req.body ?? {};
    if (typeof text !== "string" || !text.trim()) {
      res.status(400).json({ error: "Text is required for audio synthesis." });
      return;
    }

    const trimmedText = text.trim().slice(0, 1500);
    const voiceName = pickPrebuiltVoice(
      typeof gender === "string" ? gender : undefined,
      typeof preset === "string" ? preset : undefined
    );
    const cleanStyle =
      typeof style === "string" && style.trim()
        ? style.trim()
        : "Clear, natural Khmer pronunciation, steady pace";

    const attempts: Array<{ model: string; delayMs: number }> = [
      { model: "gemini-3.8-flash-lite-tts", delayMs: 0 },
      { model: "gemini-3.8-flash-lite-tts", delayMs: 500 },
      { model: "gemini-3.8-flash-tts", delayMs: 300 },
      { model: "gemini-3.8-flash-tts", delayMs: 800 },
    ];

    let lastError: unknown = null;

    for (const attempt of attempts) {
      if (attempt.delayMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, attempt.delayMs));
      }

      try {
        const response = await ttsAi.models.generateContent({
          model: attempt.model,
          contents: [
            {
              role: "user",
              parts: [
                {
                  text: trimmedText,
                  speechMetadata: {
                    style: cleanStyle,
                  },
                },
              ],
            },
          ],
          config: {
            responseModalities: ["AUDIO"],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName },
              },
            },
          },
        });

        const parts = response.candidates?.[0]?.content?.parts ?? [];
        const audioPart = parts.find((p) => p.inlineData?.data);
        const base64Audio = audioPart?.inlineData?.data;
        if (!base64Audio) {
          lastError = new Error("No audio payload returned from speech synthesizer.");
          continue;
        }

        const wavBuffer = Buffer.from(base64Audio, "base64");
        if (wavBuffer.length === 0) {
          lastError = new Error("Empty WAV buffer returned from speech synthesizer.");
          continue;
        }

        res.setHeader("Content-Type", "audio/wav");
        res.setHeader("Cache-Control", "no-store");
        res.send(wavBuffer);
        return;
      } catch (error) {
        lastError = error;
        const msg = error instanceof Error ? error.message : String(error);
        const isTransient =
          msg.includes("503") ||
          msg.includes("UNAVAILABLE") ||
          msg.includes("429") ||
          msg.includes("RESOURCE_EXHAUSTED") ||
          msg.includes("high demand");
        if (!isTransient) {
          break;
        }
      }
    }

    let friendlyMessage = "Failed to synthesize Khmer audio preview.";
    let statusCode = 502;
    if (lastError instanceof Error) {
      friendlyMessage = lastError.message;
      try {
        const parsed = JSON.parse(lastError.message);
        if (parsed?.error?.message) {
          friendlyMessage = parsed.error.message;
        }
        if (parsed?.error?.code === 503 || parsed?.error?.code === 429) {
          statusCode = 503;
        }
      } catch {
        if (
          lastError.message.includes("503") ||
          lastError.message.includes("UNAVAILABLE")
        ) {
          statusCode = 503;
        }
      }
    }

    res.status(statusCode).json({ error: friendlyMessage });
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("/{*path}", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`ApsaraVox Studio running on http://0.0.0.0:${PORT}`);
  });
}

createApp();
