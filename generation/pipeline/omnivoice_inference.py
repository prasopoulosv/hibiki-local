"""Isolated OmniVoice worker. Nothing heavy is imported until explicitly invoked."""
import argparse
import json
import os
from pathlib import Path

VERSION = "0.2.1"
# Each model at the Hugging Face commit Hibiki was tested with, so a changed or
# compromised repository can't change what gets downloaded.
MODELS = (
    ("k2-fsa/OmniVoice", "c5fdb5ccb189668d56333f77ba2629f4cd7535f4", "checkpoints"),
    ("eustlb/higgs-audio-v2-tokenizer", "528e871c2a26c4f0f7773b9754e2e1acae20899d", "checkpoints/audio_tokenizer"),
    ("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9", "asr"),
)


def download(root: Path) -> None:
    from huggingface_hub import snapshot_download
    for repo, revision, folder in MODELS:
        snapshot_download(repo, revision=revision, local_dir=str(root / folder))
    marker = root / "installed.json"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps({"version": VERSION}), encoding="utf-8")
    os.replace(temporary, marker)


def main():
    parser = argparse.ArgumentParser(description="Run the selected OmniVoice model")
    parser.add_argument("--download", type=Path)
    parser.add_argument("--job-data", type=Path)
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--answer-path", nargs="+", default=["response", "answer"])
    parser.add_argument("--language", default="en", choices=["en", "el", "zh"])
    parser.add_argument("--num-step", type=int, help="override the number of speech decoding steps")
    args = parser.parse_args()
    if args.download:
        download(args.download)
        return
    if not all((args.job_data, args.reference_audio, args.output)):
        parser.error("A job, reference audio, and output are required")
    if args.num_step is not None and args.num_step < 1:
        parser.error("The number of speech decoding steps must be positive")
    # Installation owns downloads; inference never silently fetches more models.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from cutaway_alignment import TIMING_FILE, transcribe_photo
    root = Path(os.environ["OMNIVOICE_ROOT"])
    job = json.loads(args.job_data.read_text(encoding="utf-8"))
    timing_file = args.output.parent / "cutaway_inputs" / TIMING_FILE
    timing_file.unlink(missing_ok=True)
    text = job
    for key in args.answer_path:
        text = text[key]
    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    if os.environ.get("HIBIKI_GPU_BACKEND") == "rocm" and (not torch.version.hip or device == "cpu"):
        raise RuntimeError("OmniVoice couldn't use the assigned Radeon GPU. Check the Radeon environment in Hibiki Settings.")
    model = OmniVoice.from_pretrained(str(root / "checkpoints"), device_map=device,
                                    dtype=torch.float16 if device.startswith("cuda") else torch.float32,
                                    asr_model_name=str(root / "asr"), asr_device="cpu")
    options = {"num_step": args.num_step} if args.num_step is not None else {}
    audio = model.generate(text=text, language=args.language, ref_audio=str(args.reference_audio), **options)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), audio[0], model.sampling_rate)
    photo = job.get("cutaways", {}).get("photo", {})
    if args.language == "el" and "anchor_start" in photo:
        try:
            # OmniVoice 0.2.1 already loads this pinned CPU Whisper pipeline to
            # transcribe the reference. Its public transcribe() returns text only.
            if model._asr_pipe is None:
                model.load_asr_model()
            interval = transcribe_photo(model._asr_pipe, args.output, text, photo)
            if interval:
                timing_file.write_text(json.dumps(interval), encoding="utf-8")
        except Exception as exc:
            print(f"[WARN] Couldn't time the photo cutaway: {type(exc).__name__}")


if __name__ == "__main__":
    main()
