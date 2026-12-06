import JSZip from "jszip";
import {
  VOICE_PRESETS,
  type ApsaraVoice,
  type StoryboardProject,
  type VoicePreset,
} from "../data/unifiedCatalog";
import { buildSrtFromScenes } from "./khmerUtils";

export function generateUnifiedManifestJson(
  voices: ApsaraVoice[],
  presets: Record<string, VoicePreset> = VOICE_PRESETS
): string {
  const payload = {
    name: "ApsaraVox Zero-API Unified Voice & Preset Manifest",
    mode: "local-voxcpm2-voice-cloning",
    apiKeyRequired: false,
    voxcpm2DefaultModel: "ravuthz/VoxCPM2-khmer",
    voxcpm2BaseModel: "openbmb/VoxCPM2",
    sampleRateHz: 48000,
    totalVoices: voices.length,
    presets,
    voices: voices.map((v) => ({
      id: v.id,
      name: v.name,
      language: v.language,
      gender: v.gender,
      category: v.category,
      format: v.format,
      filePath: v.filePath,
      refText: v.refText,
      recommendedPreset: v.recommendedPreset,
    })),
  };
  return JSON.stringify(payload, null, 2);
}

export function generateUnifiedVoicesCsv(voices: ApsaraVoice[]): string {
  const header = [
    "id",
    "name",
    "language",
    "gender",
    "category",
    "format",
    "filename",
    "recommended_preset",
    "ref_text",
  ];
  const rows = voices.map((v) =>
    [
      v.id,
      v.name,
      v.language,
      v.gender,
      v.category,
      v.format,
      v.filePath,
      v.recommendedPreset,
      v.refText.replace(/"/g, '""'),
    ]
      .map((cell) => `"${cell}"`)
      .join(",")
  );
  return "\uFEFF" + [header.map((h) => `"${h}"`).join(","), ...rows].join("\r\n") + "\r\n";
}

export function generateUnifiedKhmerTtsPy(): string {
  return `"""Zero-API-Key Khmer TTS & Voice Cloning Engine (VoxCPM2 48 kHz + 23 Apsara Voice Profiles)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "resources" / "unified_voices.json"
DEFAULT_MODEL = "ravuthz/VoxCPM2-khmer"


def load_unified_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"presets": {}, "voices": []}
    return json.loads(path.read_text(encoding="utf-8"))


def find_voice_entry(manifest: dict[str, Any], voice_name: str | None) -> dict[str, Any] | None:
    if not voice_name:
        return None
    target = voice_name.strip().lower()
    for voice in manifest.get("voices", []):
        if voice.get("name", "").lower() == target or str(voice.get("id", "")) == target:
            return voice
    return None


def split_khmer_sentences(text: str, max_chars: int = 180) -> list[str]:
    """Split Khmer/multilingual text into natural chunks on sentence boundaries."""
    cleaned = re.sub(r"\\r\\n?", "\\n", text).strip()
    if not cleaned:
        return []

    raw_parts = re.split(r"(?:\\.{3,}|(?<=[។៕?!;\\n]))\\s*", cleaned)
    chunks: list[str] = []
    buffer = ""

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            words = re.split(r"([\\s\\u200b]+)", part)
            sub = ""
            for token in words:
                if len(sub) + len(token) <= max_chars:
                    sub += token
                else:
                    if sub.strip():
                        chunks.append(sub.strip())
                    sub = token.strip()
                    while len(sub) > max_chars:
                        chunks.append(sub[:max_chars])
                        sub = sub[max_chars:]
            if sub.strip():
                chunks.append(sub.strip())
            continue

        candidate = f"{buffer} {part}".strip() if buffer else part
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            buffer = part

    if buffer:
        chunks.append(buffer)
    return chunks


def trim_silence(audio: np.ndarray, sample_rate: int, threshold: float = 0.008, pad_ms: int = 60) -> np.ndarray:
    if audio.size == 0:
        return audio
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    indices = np.where(mask)[0]
    pad = int(sample_rate * (pad_ms / 1000.0))
    return audio[max(0, int(indices[0]) - pad) : min(audio.shape[0], int(indices[-1]) + pad + 1)]


def load_voxcpm_model(
    model_id: str,
    device: str,
    optimize: bool,
    lora_path: str | None = None,
    lora_r: int = 32,
    lora_alpha: int = 16,
    fallback_cpu: bool = True,
):
    import torch
    from voxcpm import VoxCPM

    chosen_device = device
    if chosen_device == "auto" and torch.cuda.is_available():
        _free, total_bytes = torch.cuda.mem_get_info(0)
        total_gb = total_bytes / (1024**3)
        if total_gb < 7.2:
            print(
                f"[Notice] GPU VRAM is {total_gb:.1f} GB (< ~8 GB). Attempting load; use --device cpu --no-optimize or GGUF Q8_0 if OOM occurs.",
                file=sys.stderr,
            )

    kwargs: dict[str, Any] = {
        "load_denoiser": False,
        "device": chosen_device,
        "optimize": optimize,
    }
    if lora_path:
        from voxcpm.model.voxcpm import LoRAConfig
        kwargs["lora_config"] = LoRAConfig(enable_lm=True, enable_dit=True, r=lora_r, alpha=lora_alpha)
        kwargs["lora_weights_path"] = lora_path

    try:
        return VoxCPM.from_pretrained(model_id, **kwargs)
    except RuntimeError as exc:
        if fallback_cpu and "out of memory" in str(exc).lower() and chosen_device != "cpu":
            print("[Fallback] CUDA OOM. Reloading on CPU...", file=sys.stderr)
            torch.cuda.empty_cache()
            kwargs["device"] = "cpu"
            kwargs["optimize"] = False
            return VoxCPM.from_pretrained(model_id, **kwargs)
        raise


def synthesize_voxcpm_text(
    model: Any,
    text: str,
    style: str | None = None,
    reference_wav: str | None = None,
    prompt_wav: str | None = None,
    prompt_text: str | None = None,
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
    max_chars: int = 180,
    sentence_pause_ms: int = 180,
    do_trim: bool = True,
) -> tuple[np.ndarray, int]:
    sample_rate = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)
    chunks = split_khmer_sentences(text, max_chars=max_chars)
    if not chunks:
        return np.zeros(int(sample_rate * 0.2), dtype=np.float32), sample_rate

    silence = np.zeros(int(sample_rate * (sentence_pause_ms / 1000.0)), dtype=np.float32)
    segments: list[np.ndarray] = []

    for idx, chunk in enumerate(chunks):
        rendered_text = f"({style.strip()}) {chunk}" if style and not chunk.lstrip().startswith("(") else chunk
        gen_kwargs: dict[str, Any] = {
            "text": rendered_text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        }
        if reference_wav:
            gen_kwargs["reference_wav_path"] = reference_wav
        if prompt_wav and prompt_text:
            gen_kwargs["prompt_wav_path"] = prompt_wav
            gen_kwargs["prompt_text"] = prompt_text

        wav = np.asarray(model.generate(**gen_kwargs), dtype=np.float32).squeeze()
        segments.append(trim_silence(wav, sample_rate) if do_trim else wav)
        if idx < len(chunks) - 1 and silence.size > 0:
            segments.append(silence)

    return np.concatenate(segments), sample_rate


def resolve_voice_and_style(
    item: dict[str, Any],
    manifest: dict[str, Any],
    ref_dir: Path,
    default_preset: str | None,
    default_voice: str | None,
    cli_ref_wav: str | None = None,
    cli_prompt_wav: str | None = None,
    cli_prompt_text: str | None = None,
) -> dict[str, Any]:
    presets = manifest.get("presets", {})
    voice_name = item.get("voice") or default_voice
    voice_entry = find_voice_entry(manifest, voice_name)

    preset_key = item.get("preset") or (voice_entry.get("recommendedPreset") if voice_entry else None) or default_preset
    preset = presets.get(preset_key or "", {})

    style = item.get("style") if "style" in item else preset.get("style")
    cfg_value = float(item.get("cfg_value") or preset.get("cfg_value", 2.0))
    steps = int(item.get("inference_timesteps") or preset.get("inference_timesteps", 10))

    clone_mode = item.get("clone_mode", "continuation")
    prompt_wav = item.get("prompt_wav") or cli_prompt_wav
    prompt_text = item.get("prompt_text") or cli_prompt_text
    reference_wav = item.get("reference_wav") or cli_ref_wav

    # Auto-wire Apsara voice sample + refText from unified_voices.json for local VoxCPM2 voice cloning (0 API key)
    if clone_mode != "style_only" and voice_entry and not (prompt_wav or reference_wav):
        candidate = ref_dir / voice_entry["filePath"]
        if candidate.exists():
            if clone_mode == "zeroshot":
                reference_wav = str(candidate)
            else:
                prompt_wav = str(candidate)
                prompt_text = voice_entry["refText"]
        else:
            print(
                f"[Style Fallback] Sample '{candidate}' not found locally; synthesizing with VoxCPM2 style preset '{preset_key}'.",
                file=sys.stderr,
            )

    return {
        "voice_name": voice_entry["name"] if voice_entry else (voice_name or "Custom"),
        "style": style,
        "cfg_value": cfg_value,
        "inference_timesteps": steps,
        "prompt_wav": prompt_wav,
        "prompt_text": prompt_text,
        "reference_wav": reference_wav,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ApsaraVox Zero-API Khmer TTS (VoxCPM2 + 23 Apsara Voice Profiles)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Khmer/multilingual text to speak")
    source.add_argument("--text-file", help="Path to UTF-8 text file")
    source.add_argument("--batch-json", help="Batch JSON file")

    parser.add_argument("--voice", default="Sophon", help="Apsara voice profile name (e.g. Sophon, Maly, Sota)")
    parser.add_argument("--clone-mode", default="continuation", choices=["continuation", "zeroshot", "style_only"])
    parser.add_argument("--preset", default=None, help="VoxCPM2 preset (news_anchor, storyteller, short_reel, teacher)")
    parser.add_argument("--style", default=None, help="Explicit VoxCPM2 style description")
    parser.add_argument("--reference-wav", default=None, help="Override zero-shot reference WAV/MP3")
    parser.add_argument("--prompt-wav", default=None, help="Override continuation prompt WAV/MP3")
    parser.add_argument("--prompt-text", default=None, help="Override transcript of --prompt-wav")

    parser.add_argument("--manifest", default=str(MANIFEST_PATH), help="Unified voices JSON manifest")
    parser.add_argument("--reference-dir", default="voices", help="Folder holding local Apsara .mp3/.wav samples")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local folder")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-optimize", action="store_true")
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--output", default="output.wav")
    parser.add_argument("--output-dir", default="tts_out")
    parser.add_argument("--max-chars", type=int, default=180)
    parser.add_argument("--sentence-pause-ms", type=int, default=180)
    parser.add_argument("--no-trim", action="store_true")
    args = parser.parse_args()

    manifest = load_unified_manifest(Path(args.manifest))
    ref_dir = Path(args.reference_dir)
    vox_model = load_voxcpm_model(args.model, args.device, not args.no_optimize, args.lora_path)

    if args.batch_json:
        items = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for idx, item in enumerate(items):
            item_id = item.get("id") or f"line_{idx + 1:03d}"
            if "clone_mode" not in item:
                item["clone_mode"] = args.clone_mode
            resolved = resolve_voice_and_style(
                item, manifest, ref_dir, args.preset, args.voice, args.reference_wav, args.prompt_wav, args.prompt_text
            )
            out_wav = out_dir / f"{item_id}.wav"
            wav, sr = synthesize_voxcpm_text(
                vox_model,
                item["text"],
                style=resolved["style"],
                reference_wav=resolved["reference_wav"],
                prompt_wav=resolved["prompt_wav"],
                prompt_text=resolved["prompt_text"],
                cfg_value=resolved["cfg_value"],
                inference_timesteps=resolved["inference_timesteps"],
                max_chars=args.max_chars,
                sentence_pause_ms=args.sentence_pause_ms,
                do_trim=not args.no_trim,
            )
            sf.write(str(out_wav), wav, sr)
            dur = round(float(wav.shape[0]) / float(sr), 3)
            print(f"[{idx + 1}/{len(items)}] {out_wav.name} ({dur:.2f}s) | voice={resolved['voice_name']}")
            results.append({
                "id": item_id,
                "voice": resolved["voice_name"],
                "wav_path": str(out_wav),
                "sample_rate": sr,
                "duration_sec": dur,
                "text": item["text"],
            })

        (out_dir / "audio_manifest.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Batch complete: {len(results)} WAV files written to {out_dir}")
        return

    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    resolved = resolve_voice_and_style(
        {"clone_mode": args.clone_mode, **({"style": args.style} if args.style else {})},
        manifest,
        ref_dir,
        args.preset,
        args.voice,
        args.reference_wav,
        args.prompt_wav,
        args.prompt_text,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav, sr = synthesize_voxcpm_text(
        vox_model,
        text,
        style=resolved["style"],
        reference_wav=resolved["reference_wav"],
        prompt_wav=resolved["prompt_wav"],
        prompt_text=resolved["prompt_text"],
        cfg_value=resolved["cfg_value"],
        inference_timesteps=resolved["inference_timesteps"],
        max_chars=args.max_chars,
        sentence_pause_ms=args.sentence_pause_ms,
        do_trim=not args.no_trim,
    )
    sf.write(str(out_path), wav, sr)
    print(f"Saved {out_path} ({wav.shape[0] / sr:.2f}s @ {sr} Hz) using '{resolved['voice_name']}'")


if __name__ == "__main__":
    main()
`;
}

export function generateUnifiedVideoPipelinePy(): string {
  return `"""Zero-API-Key Khmer Video Assembly Pipeline (VoxCPM2 + 23 Apsara Voice Profiles + FFmpeg + SRT)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SCRIPT_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    if dry_run:
        print("[DRY-RUN]", " ".join(cmd))
        return
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def parse_resolution(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{value}'. Expected WxH.")
    return int(parts[0]), int(parts[1])


def generate_batch_audio(storyboard: dict[str, Any], storyboard_dir: Path, audio_dir: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    batch_items = []
    for idx, scene in enumerate(storyboard["scenes"]):
        scene_id = scene.get("id") or f"scene_{idx + 1:02d}"
        batch_items.append({
            "id": scene_id,
            "text": scene["text"],
            "voice": scene.get("voice") or storyboard.get("default_voice", "Sophon"),
            "preset": scene.get("preset") or storyboard.get("default_preset", "teacher"),
            "clone_mode": scene.get("clone_mode", "continuation"),
            **({"style": scene["customStyle"]} if scene.get("customStyle") else {}),
        })

    audio_dir.mkdir(parents=True, exist_ok=True)
    batch_json_path = audio_dir / "batch_tts.json"
    batch_json_path.write_text(json.dumps(batch_items, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_arg = storyboard.get("voices_manifest", "resources/unified_voices.json")
    manifest_path = Path(manifest_arg)
    if not manifest_path.is_absolute():
        manifest_path = (storyboard_dir.parent / manifest_path).resolve()

    ref_dir_arg = storyboard.get("reference_dir", "voices")
    ref_dir = Path(ref_dir_arg)
    if not ref_dir.is_absolute():
        ref_dir = (storyboard_dir.parent / ref_dir).resolve()

    device = args.device if args.device != "auto" else storyboard.get("device", "auto")

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "khmer_tts.py"),
        "--batch-json", str(batch_json_path),
        "--output-dir", str(audio_dir),
        "--manifest", str(manifest_path),
        "--reference-dir", str(ref_dir),
        "--model", args.model or storyboard.get("model", "ravuthz/VoxCPM2-khmer"),
        "--device", device,
    ]
    if args.no_optimize or device == "cpu":
        cmd.append("--no-optimize")

    run_cmd(cmd, dry_run=args.dry_run)
    if args.dry_run:
        return [{"id": x["id"], "wav_path": str(audio_dir / f"{x['id']}.wav"), "duration_sec": 3.0, "text": x["text"]} for x in batch_items]
    return json.loads((audio_dir / "audio_manifest.json").read_text(encoding="utf-8"))


def render_scene_clip(
    scene: dict[str, Any],
    wav_path: Path,
    audio_dur: float,
    out_clip: Path,
    storyboard_dir: Path,
    width: int,
    height: int,
    fps: int,
    dry_run: bool = False,
) -> float:
    pause_sec = float(scene.get("pause_ms", 350)) / 1000.0
    total_dur = round(audio_dur + pause_sec, 3)

    media_rel = scene.get("media", "")
    media_path = Path(media_rel)
    if media_rel and not media_path.is_absolute():
        media_path = (storyboard_dir / media_path).resolve()

    if media_path.suffix.lower() in IMAGE_EXTS:
        video_candidate = media_path.with_suffix(".mp4")
        if video_candidate.exists():
            media_path = video_candidate

    if not dry_run and (not media_rel or not media_path.exists()):
        raise FileNotFoundError(f"Scene '{scene.get('id', '?')}' media not found: {media_path}")

    scale_pad = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p"
    )

    cmd = ["ffmpeg", "-y"]
    ext = media_path.suffix.lower() if media_rel else ""

    if ext in IMAGE_EXTS or not ext:
        cmd.extend(["-loop", "1", "-t", f"{total_dur:.3f}", "-i", str(media_path)])
        if scene.get("ken_burns"):
            frames = max(1, int(round(total_dur * fps)))
            vf = (
                f"scale={int(width * 1.15)}:{int(height * 1.15)}:force_original_aspect_ratio=increase,"
                f"crop={int(width * 1.15)}:{int(height * 1.15)},"
                f"zoompan=z='min(zoom+0.0008,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s={width}x{height}:fps={fps},format=yuv420p"
            )
        else:
            vf = f"fps={fps},{scale_pad}"
    elif ext in VIDEO_EXTS:
        cmd.extend(["-stream_loop", "-1", "-t", f"{total_dur:.3f}", "-i", str(media_path)])
        vf = f"fps={fps},{scale_pad}"
    else:
        raise ValueError(f"Unsupported media extension '{ext}'")

    cmd.extend(["-i", str(wav_path)])
    af = f"apad=whole_dur={total_dur:.3f},aformat=sample_rates=48000:channel_layouts=stereo"
    cmd.extend([
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", vf, "-af", af,
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_clip),
    ])
    run_cmd(cmd, dry_run=dry_run)
    return total_dur


def assemble_video(args: argparse.Namespace) -> None:
    if not args.dry_run:
        for binary in ("ffmpeg", "ffprobe"):
            if not shutil.which(binary):
                raise EnvironmentError(f"Required binary '{binary}' not found on PATH.")

    storyboard_path = Path(args.storyboard).resolve()
    storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
    storyboard_dir = storyboard_path.parent
    out_dir = Path(args.output_dir).resolve()
    audio_dir = out_dir / "audio"
    clips_dir = out_dir / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    width, height = parse_resolution(storyboard.get("resolution", "1920x1080"))
    fps = int(storyboard.get("fps", 30))
    manifest = generate_batch_audio(storyboard, storyboard_dir, audio_dir, args)

    clip_paths: list[Path] = []
    srt_entries: list[tuple[float, float, str]] = []
    cursor = 0.0

    for scene, audio_info in zip(storyboard["scenes"], manifest):
        scene_id = audio_info["id"]
        wav_path = Path(audio_info["wav_path"])
        audio_dur = float(audio_info["duration_sec"])
        clip_path = clips_dir / f"{scene_id}.mp4"
        scene_dur = render_scene_clip(scene, wav_path, audio_dur, clip_path, storyboard_dir, width, height, fps, args.dry_run)
        clip_paths.append(clip_path)
        srt_entries.append((cursor, cursor + audio_dur, scene["text"]))
        cursor += scene_dur

    srt_path = out_dir / "subtitles.srt"
    srt_blocks = [f"{i}\\n{format_srt_time(s)} --> {format_srt_time(e)}\\n{t.strip()}\\n" for i, (s, e, t) in enumerate(srt_entries, 1)]
    srt_path.write_text("\\n".join(srt_blocks), encoding="utf-8")

    concat_list_path = out_dir / "concat_list.txt"
    concat_list_path.write_text("\\n".join(f"file '{p.as_posix()}'" for p in clip_paths) + "\\n", encoding="utf-8")

    final_path = out_dir / "final_video.mp4"
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list_path), "-c", "copy", str(final_path)], dry_run=args.dry_run)
    print(f"Done! Video: {final_path} | Subtitles: {srt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ApsaraVox Zero-API Video Pipeline")
    parser.add_argument("--storyboard", required=True)
    parser.add_argument("--output-dir", default="build_video")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-optimize", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    assemble_video(parser.parse_args())
`;
}

export function generateLowVramGuideMd(): string {
  return `# Low-VRAM (4 GB GPU) & CPU Optimization Guide (Zero API Cost)

Standard PyTorch \`ravuthz/VoxCPM2-khmer\` / \`openbmb/VoxCPM2\` (2B parameters) typically uses ~8 GB VRAM.
If your GPU has **4 GB VRAM** (e.g., RTX 3050 Laptop) or no GPU:

## Option 1: CPU Mode in Python (\`voxcpm\`)
Pass \`--device cpu --no-optimize\` to \`scripts/khmer_tts.py\` or \`scripts/video_pipeline.py\`.
Uses system RAM (~6-8 GB RAM) with zero VRAM limits and zero API keys.

## Option 2: Quantized GGUF via \`llama.cpp-omni\` (Recommended for 4 GB VRAM)
Using GGUF \`Q8_0\` (~1.6 GB BaseLM) + \`F16\` Acoustic weights fits inside 4 GB VRAM:

\`\`\`powershell
git clone https://github.com/tc-mb/llama.cpp-omni.git
cd llama.cpp-omni
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target voxcpm2-cli --config Release -j
huggingface-cli download ggml-org/VoxCPM2-GGUF --local-dir .\\models\\voxcpm2-gguf
.\\build\\bin\\Release\\voxcpm2-cli --baselm .\\models\\voxcpm2-gguf\\VoxCPM2-BaseLM-Q8_0.gguf --acoustic .\\models\\voxcpm2-gguf\\VoxCPM2-Acoustic-F16.gguf --prompt "(Warm clear voice) សួស្តី!" --output output.wav
\`\`\`
`;
}

export function generateUnifiedReadmeMd(): string {
  return `# ApsaraVox Zero-API Khmer TTS & Video Kit (VoxCPM2 + 23 Apsara Voices)

កញ្ចប់បញ្ចូលគ្នាដោយ **មិនប្រើ API Key (0 API Cost ១០០%)** រវាង **VoxCPM2** (48 kHz Local TTS & FFmpeg Video Pipeline) និង **បញ្ជីសំឡេង Apsara ទាំង ២៣** (\`Maly\`, \`Arun\`, \`Bora\`, \`Sophon\`, \`Sota\`...) ដែលមានឯកសារសំឡេងដើមភ្ជាប់មកជាមួយស្រាប់ក្នុង \`voices/\`។

## ១. រចនាសម្ព័ន្ធឯកសារបញ្ចូលគ្នា
- \`voices/\` — **ឯកសារសំឡេងដើម Apsara ទាំង ២៣ (\`.mp3\` / \`.wav\`)** ភ្ជាប់មកស្រាប់សម្រាប់ Auto Voice Cloning
- \`scripts/khmer_tts.py\` — បម្លែងអក្សរខ្មែរទៅជា WAV 48 kHz លើកុំព្យូទ័រផ្ទាល់ និងភ្ជាប់ **Auto Voice Cloning** ជាមួយ \`voices/\` + \`refText\` ដោយស្វ័យប្រវត្តិ
- \`scripts/video_pipeline.py\` — ផ្គុំរូបភាព/វីដេអូ + សំឡេង + Subtitle \`.srt\` ដោយស្វ័យប្រវត្តិជាមួយ FFmpeg
- \`resources/unified_voices.json\` — បញ្ជីសំឡេងទាំង ២៣ (១៩ ខ្មែរ + ៤ អង់គ្លេស) បញ្ចូលគ្នាជាមួយ Preset ទាំង ៤ (\`news_anchor\`, \`storyteller\`, \`short_reel\`, \`teacher\`)
- \`resources/voices.csv\` — តារាង Excel / Google Sheets (UTF-8 BOM)
- \`examples/storyboard.json\` និង \`examples/subtitles.srt\` — គម្រោងវីដេអូ និង Subtitle សម្រាប់ CapCut / Premiere Pro / DaVinci Resolve
- \`references/low_vram_gguf_guide.md\` — ការណែនាំសម្រាប់ GPU 4 GB (GGUF Q8_0) ឬ CPU

## ២. របៀបប្រើប្រាស់ (ឥតគិតថ្លៃ API ១០០%)
### A. បង្កើតសំឡេងពីសំឡេងគំរូ Apsara ទាំង ២៣ (Voice Cloning ភ្លាមៗ)
ឯកសារសំឡេងគំរូទាំង ២៣ (\`Maly.mp3\`, \`Sophon.wav\`, \`Sota.wav\`...) មានរួចជាស្រេចក្នុង Folder \`voices/\`៖
\`\`\`bash
pip install voxcpm soundfile numpy torch
python scripts/khmer_tts.py --voice Sophon --text "សួស្តីអ្នកទាំងអស់គ្នា!" --output sophon_out.wav
\`\`\`

### B. ផលិតវីដេអូ + Subtitle ស្វ័យប្រវត្តិ
\`\`\`bash
python scripts/video_pipeline.py --storyboard examples/storyboard.json --output-dir build_video --device auto
\`\`\`
`;
}

export async function buildMergedZipBlob(
  voices: ApsaraVoice[],
  storyboard: StoryboardProject
): Promise<Blob> {
  const zip = new JSZip();
  zip.file("README.md", generateUnifiedReadmeMd());
  zip.file("scripts/khmer_tts.py", generateUnifiedKhmerTtsPy());
  zip.file("scripts/video_pipeline.py", generateUnifiedVideoPipelinePy());
  zip.file("resources/unified_voices.json", generateUnifiedManifestJson(voices));
  zip.file("resources/voices.csv", generateUnifiedVoicesCsv(voices));
  zip.file("resources/voice_presets.json", JSON.stringify(VOICE_PRESETS, null, 2));
  zip.file("references/low_vram_gguf_guide.md", generateLowVramGuideMd());

  const cleanStoryboard = {
    ...storyboard,
    scenes: storyboard.scenes.map(
      ({
        localMediaUrl: _m,
        localMediaType: _t,
        localAudioUrl: _a,
        measuredDurationSec: _d,
        ...rest
      }) => rest
    ),
  };
  zip.file("examples/storyboard.json", JSON.stringify(cleanStoryboard, null, 2));
  zip.file("examples/subtitles.srt", buildSrtFromScenes(storyboard.scenes));

  await Promise.all(
    voices.map(async (voice) => {
      if (!voice.sampleUrl) return;
      try {
        const res = await fetch(voice.sampleUrl);
        if (!res.ok) return;
        const buf = await res.arrayBuffer();
        if (buf.byteLength > 0) {
          zip.file(`voices/${voice.filePath}`, buf);
        }
      } catch {
        // Skip individual file fetch failures gracefully so the ZIP still exports
      }
    })
  );

  return zip.generateAsync({ type: "blob" });
}
