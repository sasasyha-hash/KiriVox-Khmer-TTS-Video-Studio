import { VOICE_PRESETS, type ApsaraVoice, type PresetKey } from "../data/unifiedCatalog";

export async function synthesizeKhmerPreview(params: {
  text: string;
  voice?: ApsaraVoice;
  preset?: PresetKey;
  styleOverride?: string;
}): Promise<{ url: string; blob: Blob }> {
  const presetObj = params.preset ? VOICE_PRESETS[params.preset] : undefined;
  const res = await fetch("/api/tts/listen", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text: params.text,
      gender: params.voice?.gender ?? "female",
      preset: params.preset ?? params.voice?.recommendedPreset ?? "teacher",
      style: params.styleOverride ?? presetObj?.style,
    }),
  });

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(errBody.error || `Speech preview failed (HTTP ${res.status})`);
  }

  const contentType = res.headers.get("content-type") || "";
  if (!contentType.startsWith("audio/")) {
    throw new Error("Unexpected response format from speech preview endpoint.");
  }

  const blob = await res.blob();
  if (blob.size === 0) {
    throw new Error("Received empty audio buffer.");
  }

  return {
    url: URL.createObjectURL(blob),
    blob,
  };
}
