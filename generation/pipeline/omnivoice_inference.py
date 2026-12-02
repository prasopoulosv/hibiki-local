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
KERNEL_REPO = "kernels-community/liger-kernels"
# The Triton build can run with PyTorch 2.8 on Linux CUDA.
KERNEL_REVISION = "2f438996e49be98739e35ed96eb6553683490ee9"


def download(root: Path) -> None:
    from huggingface_hub import snapshot_download
    for repo, revision, folder in MODELS:
        snapshot_download(repo, revision=revision, local_dir=str(root / folder))
    marker = root / "installed.json"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps({"version": VERSION}), encoding="utf-8")
    os.replace(temporary, marker)


def download_kernels(root: Path) -> None:
    import torch

    if not torch.cuda.is_available() or torch.version.hip:
        return
    os.environ["KERNELS_CACHE"] = str(root.resolve() / "kernels")
    from kernels import install_kernel

    options = {"revision": KERNEL_REVISION, "backend": "cuda"}
    try:
        install_kernel(KERNEL_REPO, local_files_only=True, **options)
    except FileNotFoundError:
        install_kernel(KERNEL_REPO, **options)


def set_kernels(llm, device: str, mapping) -> None:
    import torch
    from kernels import KernelizeFallback, Mode, kernelize, use_kernel_mapping

    with torch.cuda.device(device), use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(llm, mode=Mode.INFERENCE, device=torch.device(device), use_fallback=KernelizeFallback.ALL)


def optimize_kernels(model, root: Path, device: str) -> bool:
    cache = root.resolve() / "kernels"
    if not device.startswith("cuda:") or not cache.is_dir():
        return False
    os.environ["KERNELS_CACHE"] = str(cache)
    try:
        from kernels import LayerRepository, get_kernelized_layers
    except ImportError as exc:
        print(f"[WARN] Couldn't load the optional OmniVoice CUDA kernel library: {exc}")
        return False

    try:
        mapping = {name: {"cuda": LayerRepository(KERNEL_REPO, revision=KERNEL_REVISION, layer_name=layer)}
                   for name, layer in (("rotary_pos_emb", "liger_rotary_pos_emb_layer"), ("RMSNorm", "LigerRMSNorm"))}
        set_kernels(model.llm, device, mapping)
    except Exception as exc:
        print(f"[WARN] Couldn't enable all optional OmniVoice CUDA kernels: {exc}")
    active = get_kernelized_layers(model.llm)
    if active.funcs or active.layers:
        print("[INFO] Using the cached OmniVoice CUDA kernels.")
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Run the selected OmniVoice model")
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--download", type=Path)
    setup.add_argument("--download-kernels", type=Path)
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
    if args.download_kernels:
        download_kernels(args.download_kernels)
        return
    if not all((args.job_data, args.reference_audio, args.output)):
        parser.error("A job, reference audio, and output are required")
    if args.num_step is not None and args.num_step < 1:
        parser.error("The number of speech decoding steps must be positive")
    # Installation owns downloads; inference never silently fetches more models.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Keep Transformers' automatic kernel discovery off. Enable pinned kernels below.
    os.environ["USE_HUB_KERNELS"] = "0"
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
    optimized = not torch.version.hip and optimize_kernels(model, root, device)
    options = {"text": text, "language": args.language, "ref_audio": str(args.reference_audio)}
    if args.num_step is not None:
        options["num_step"] = args.num_step
    try:
        audio = model.generate(**options)
    except Exception:
        if not optimized:
            raise
        print("[WARN] Speech generation with the optional CUDA kernels failed. Trying standard PyTorch operations.")
        set_kernels(model.llm, device, {})
        audio = model.generate(**options)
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
