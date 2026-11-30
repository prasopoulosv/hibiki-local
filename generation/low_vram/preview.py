"""Render a short Wav2Lip preview and record which inference provider ran it."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import cv2
import imageio_ffmpeg
import librosa
import numpy as np
import onnxruntime as ort
from scipy.signal import lfilter

from model import FACE_SIZE, MEL_BANDS, MEL_STEPS, prepare_model

GENERATION = Path(__file__).resolve().parents[1]
CACHE = GENERATION.parent / ".hibiki" / "low-vram"
SAMPLES = GENERATION / "data" / "generation_db" / "driving_samples" / "fred_hirasuna"
SAMPLE_RATE = 16000
HOP_SIZE = 200
FFT_SIZE = 800


def _ffmpeg(*args: str) -> list[str]:
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", *args]


def _voice(text: str, language: str, reference: Path, work: Path) -> Path:
    voice = GENERATION / "pipeline" / "omnivoice_inference.py"
    root = GENERATION / "models" / "OmniVoice"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "installed.json").is_file():
        subprocess.run([sys.executable, str(voice), "--download", str(root)], check=True)
    short_reference = work / "voice-reference.wav"
    subprocess.run(_ffmpeg("-i", str(reference), "-t", "6", "-vn", "-c:a", "pcm_s16le", str(short_reference)),
                   check=True)
    job = work / "speech.json"
    job.write_text(json.dumps({"response": {"answer": text}}, ensure_ascii=False), encoding="utf-8")
    output = work / "speech.wav"
    subprocess.run(
        [sys.executable, str(voice), "--job-data", str(job), "--reference-audio", str(short_reference),
         "--output", str(output), "--language", language, "--num-step", "8"],
        env={**os.environ, "OMNIVOICE_ROOT": str(root), "CUDA_VISIBLE_DEVICES": "",
             "HIBIKI_GPU_BACKEND": "directml"},
        check=True,
    )
    return output


def _audio_features(audio: Path, seconds: float, work: Path) -> tuple[Path, np.ndarray, float]:
    # Use the same trimmed audio for the model and the final MP4.
    trimmed = work / "audio.wav"
    subprocess.run(_ffmpeg("-i", str(audio), "-t", str(seconds), "-vn", "-ac", "1",
                            "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(trimmed)), check=True)
    with wave.open(str(trimmed), "rb") as track:
        samples = np.frombuffer(track.readframes(track.getnframes()), dtype="<i2")
    if samples.size == 0:
        raise ValueError("The audio file has no samples in the selected clip.")
    waveform = lfilter([1, -0.97], [1], samples.astype(np.float32) / 32768).astype(np.float32)
    spectrum = abs(librosa.stft(waveform, n_fft=FFT_SIZE, hop_length=HOP_SIZE, pad_mode="reflect"))
    filters = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=FFT_SIZE, n_mels=MEL_BANDS, fmin=55, fmax=7600)
    db = 20 * np.log10(np.maximum(1e-5, filters @ spectrum)) - 20
    mel = np.clip((db + 100) * 0.08 - 4, -4, 4).astype(np.float32)
    mel = np.pad(mel, ((0, 0), (0, max(0, MEL_STEPS - mel.shape[1]))), mode="edge")
    return trimmed, mel, samples.size / SAMPLE_RATE


def _session(model: Path, work: Path, device: str, adapter: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(work / "inference")
    options.intra_op_num_threads = 2
    providers = ["CPUExecutionProvider"]
    if device == "directml":
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise ValueError("ONNX Runtime DirectML is unavailable. Use the Windows preview environment.")
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [("DmlExecutionProvider", {"device_id": adapter})]
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    if device == "directml":
        session.disable_fallback()
        if "DmlExecutionProvider" not in session.get_providers():
            raise RuntimeError("DirectML could not start on the selected adapter.")
    return session


def _providers(events: list[dict], device: str) -> Counter:
    providers = Counter(event.get("args", {}).get("provider") for event in events)
    providers.pop(None, None)
    if device == "directml" and (
        not providers["DmlExecutionProvider"] or providers["CPUExecutionProvider"]
    ):
        raise RuntimeError("The inference profile did not verify DirectML execution.")
    return providers


@contextmanager
def _gpu_memory(work: Path, device: str):
    """Sample process VRAM through Windows' locale-independent GPU counters."""
    readings = {"samples": 0, "peak_dedicated_bytes": None, "peak_shared_bytes": None}
    if device != "directml" or sys.platform != "win32":
        yield readings
        return

    stop = work / "stop-gpu-samples"
    script = r"""
$ErrorActionPreference = 'Stop'
$prefix = "pid_$($env:HIBIKI_PREVIEW_PID)_"
$query = "Name LIKE '$prefix%'"
$count = 0
$dedicated = 0
$shared = 0
do {
    try {
        $rows = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -Filter $query |
            Where-Object { $_.Name.StartsWith($prefix) }
        if ($rows) {
            $dedicated = [Math]::Max($dedicated, ($rows | Measure-Object -Property DedicatedUsage -Sum).Sum)
            $shared = [Math]::Max($shared, ($rows | Measure-Object -Property SharedUsage -Sum).Sum)
            $count++
        }
    } catch { break }
    Start-Sleep -Milliseconds 250
} while (-not (Test-Path -LiteralPath $env:HIBIKI_PREVIEW_STOP))
if ($count) {
    @{samples=$count; peak_dedicated_bytes=$dedicated; peak_shared_bytes=$shared} | ConvertTo-Json -Compress
}
"""
    try:
        monitor = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            env={**os.environ, "HIBIKI_PREVIEW_PID": str(os.getpid()), "HIBIKI_PREVIEW_STOP": str(stop)},
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except OSError:
        yield readings
        return
    try:
        yield readings
    finally:
        stop.touch()
        try:
            output, _ = monitor.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.communicate()
        else:
            try:
                sample = json.loads(output)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(sample, dict):
                    readings.update(sample)


def _face_box(frame: np.ndarray, box: list[int] | None) -> tuple[int, int, int, int]:
    height, width = frame.shape[:2]
    if box is None:
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), minSize=(48, 48))
        if not len(faces):
            raise ValueError("No face was detected in the first frame. Use a front-facing clip or pass --face-box.")
        x, y, w, h = (int(value) for value in max(faces, key=lambda face: face[2] * face[3]))
        box = [max(0, x - 6), max(0, y - 4), min(width, x + w + 6) - max(0, x - 6),
               min(height, y + h + 15) - max(0, y - 4)]
    x, y, w, h = box
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError("The face box must be inside the video frame.")
    return x, y, w, h


def _render(session: ort.InferenceSession, reference: Path, audio: Path, mel: np.ndarray,
            duration: float, box: list[int] | None, output: Path) -> int:
    capture = cv2.VideoCapture(str(reference))
    try:
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read a video frame and frame rate from the reference clip.")
        height, width = frame.shape[:2]
        x, y, w, h = _face_box(frame, box)
        frames = max(1, math.ceil(duration * fps))
        command = _ffmpeg(
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "pipe:0", "-i", str(audio),
            "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "fast",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(output),
        )
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, encoder.stdin:
            for index in range(frames):
                face = cv2.resize(frame[y:y + h, x:x + w], (FACE_SIZE, FACE_SIZE))
                masked = face.copy()
                masked[FACE_SIZE // 2:] = 0
                pixels = np.concatenate([masked, face], axis=2).transpose(2, 0, 1)[None]
                pixels = np.ascontiguousarray(pixels, dtype=np.float32) / 255
                start = min(int(index * SAMPLE_RATE / (fps * HOP_SIZE)), mel.shape[1] - MEL_STEPS)
                prediction = session.run(["mouth"], {"mel": mel[None, None, :, start:start + MEL_STEPS], "face": pixels})[0]
                mouth = np.rint(np.clip(prediction[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
                frame[y:y + h, x:x + w] = cv2.resize(mouth, (w, h))
                cv2.putText(frame, "Hibiki lip-sync preview", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, "Hibiki lip-sync preview", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
                encoder.stdin.write(frame.tobytes())
                if index + 1 == frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError("Could not loop the reference video.")
        if encoder.returncode != 0:
            raise RuntimeError("FFmpeg could not encode the preview.")
        return frames
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--adapter", type=int, default=0, help="DirectML adapter index")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--output", type=Path, default=CACHE / "preview.mp4")
    parser.add_argument("--reference", type=Path, default=SAMPLES / "reference_talking_video.mp4")
    parser.add_argument("--reference-audio", type=Path, default=SAMPLES / "sample_audio.wav")
    parser.add_argument("--face-box", nargs=4, type=int, metavar="PIXEL", help="fixed crop as x y width height")
    parser.add_argument("--language", choices=("en", "el", "zh"), default="en")
    audio_source = parser.add_mutually_exclusive_group()
    audio_source.add_argument("--audio", type=Path, help="audio for the preview")
    audio_source.add_argument("--text", help="synthesize speech with the optional CPU OmniVoice environment")
    args = parser.parse_args()
    if args.device == "directml" and sys.platform != "win32":
        parser.error("DirectML requires Windows. Use --device cpu to check encoding without the GPU.")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.adapter < 0:
        parser.error("Seconds must be positive and the adapter index must be at least zero.")
    args.output = args.output.resolve()
    report_path = args.output.with_suffix(".json")
    if args.output.suffix.lower() != ".mp4" or args.output.exists() or report_path.exists():
        parser.error("Choose a new .mp4 output path for the video and report.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model = prepare_model(CACHE)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        work = Path(folder)
        audio = _voice(args.text, args.language, args.reference_audio.resolve(), work) if args.text else (
            args.audio or args.reference_audio)
        audio, mel, duration = _audio_features(audio, args.seconds, work)
        started = time.monotonic()
        with _gpu_memory(work, args.device) as memory:
            session = _session(model, work, args.device, args.adapter)
            rendered = work / "preview.mp4"
            frames = _render(session, args.reference, audio, mel, duration, args.face_box, rendered)
            events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))
            providers = _providers(events, args.device)
        report = {
            "model": model.stem,
            "device": args.device,
            "adapter_index": args.adapter if args.device == "directml" else None,
            "inference_frames": frames,
            "audio_seconds": round(duration, 3),
            "render_seconds": round(time.monotonic() - started, 3),
            "onnx_profile_events_by_provider": providers,
            "windows_gpu_memory": memory,
        }
        report_file = report_path.open("x", encoding="utf-8")
        try:
            with report_file:
                report_file.write(json.dumps(report, indent=2) + "\n")
            if args.output.exists():
                raise FileExistsError(f"Preview output already exists at {args.output}")
            rendered.replace(args.output)
        except OSError:
            report_path.unlink(missing_ok=True)
            raise
    print(f"Video saved to {args.output}")
    print(f"Measurements saved to {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
