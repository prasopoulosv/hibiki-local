"""Export the upstream, noncommercial Wav2Lip GAN checkpoint for this preview."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

CHECKPOINT = ("https://drive.usercontent.google.com/download"
              "?id=15G3U08c8xsCkOqQxE38Z2XXDnPcOptNk&export=download&confirm=t")
CHECKPOINT_SHA256 = "180cfd49d31d47f195d5bfc62830ffe2c40724b7bbbce6faadc73ac6ab1a3b8e"
FACE_SIZE = 96
MEL_STEPS = 16
MEL_BANDS = 80


def _download(url: str, expected_hash: str, path: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as file:
        shutil.copyfileobj(response, file)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"The publisher's {path.name} download did not match its expected checksum.")


def prepare_model(cache: Path) -> Path:
    model = cache / f"wav2lip-gan-{CHECKPOINT_SHA256[:12]}.onnx"
    if model.is_file():
        return model

    import onnx
    import torch

    torch.set_num_threads(1)
    cache.mkdir(parents=True, exist_ok=True)
    print("Downloading the pinned Wav2Lip GAN checkpoint and preparing it for ONNX.", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        weights = work / "wav2lip-gan.pth"
        _download(CHECKPOINT, CHECKPOINT_SHA256, weights)
        # The publisher ships this model as TorchScript. Load it only after
        # verifying the exact artifact above, and accept no arbitrary weights.
        network = torch.jit.load(str(weights), map_location="cpu").eval()
        exported = work / "wav2lip-gan.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                network,
                (torch.zeros(1, 1, MEL_BANDS, MEL_STEPS), torch.zeros(1, 6, FACE_SIZE, FACE_SIZE)),
                exported,
                input_names=["mel", "face"],
                output_names=["mouth"],
                opset_version=17,
                dynamo=False,
            )
        onnx.checker.check_model(exported)
        exported.replace(model)
    return model
