import argparse
import gc
import json
import os
from pathlib import Path

import torch
from indextts.infer_v2 import IndexTTS2
from transformers import LogitsProcessor, LogitsProcessorList

# Codes are ~50 per second, so the hold lets the last syllable sound ~0.25 s longer.
STOP_HOLD_CODES = 12
STOP_LEAN = 0.05


class HoldStop(LogitsProcessor):
    """Keep the voice going a moment after it first leans toward stopping.

    IndexTTS ends the audio at the first stop token it samples, and that token tends to
    arrive while the last syllable is still sounding, which clips it (upstream
    index-tts#247, #488, #523, #633). Once p(stop) first reaches `lean`, the stop token
    is banned for `hold` more codes; after that it is sampled as usual.
    """

    def __init__(self, stop_token, hold, lean):
        self.stop_token = stop_token
        self.hold = hold
        self.lean = lean
        self.step = 0
        self.leaning_at = None

    def __call__(self, input_ids, scores):
        p_stop = torch.softmax(scores.float(), dim=-1)[:, self.stop_token]
        if self.leaning_at is None and bool((p_stop >= self.lean).any()):
            self.leaning_at = self.step
        if self.leaning_at is None or self.step - self.leaning_at < self.hold:
            scores[:, self.stop_token] = -float("inf")
        self.step += 1
        return scores


def free_emotion_model(engine):
    """Drop IndexTTS's emotion-text model (~1.1 GB of GPU memory).

    It only reads emotions described in words (use_emo_text), which Hibiki never passes.
    Freeing it is what lets beam search fit on a 10 GB card.
    """
    del engine.qwen_emo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hold_stop(engine, hold=STOP_HOLD_CODES, lean=STOP_LEAN):
    """Give every speech-code generation (one per text segment) its own HoldStop."""
    generate = engine.gpt.inference_model.generate

    def generate_with_hold(*args, logits_processor=None, **kwargs):
        processors = LogitsProcessorList(logits_processor or [])
        processors.append(HoldStop(engine.stop_mel_token, hold, lean))
        return generate(*args, logits_processor=processors, **kwargs)

    engine.gpt.inference_model.generate = generate_with_hold


def parse_args():
    parser = argparse.ArgumentParser(description="Run one IndexTTS-2 synthesis job")
    parser.add_argument("--job-data", type=Path, required=True)
    parser.add_argument("--reference-audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--answer-path", nargs="+", default=["response", "answer"])
    return parser.parse_args()


def nested_value(data, path):
    value = data
    for key in path:
        value = value[key]
    return value


def main():
    args = parse_args()
    if os.environ.get("HIBIKI_LANGUAGE", "en") not in {"en", "zh"}:
        raise ValueError("IndexTTS-2 does not support this persona's language. Select a compatible model in Settings.")
    if not args.reference_audio.is_file():
        raise FileNotFoundError(f"Reference audio not found: {args.reference_audio}")

    job_data = json.loads(args.job_data.read_text(encoding="utf-8"))
    text = nested_value(job_data, args.answer_path)
    model_dir = Path(
        os.environ.get("INDEXTTS2_MODEL_DIR", Path.cwd() / "checkpoints_2")
    ).expanduser()
    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading IndexTTS-2 on {device}")
    engine = IndexTTS2(
        cfg_path=str(model_dir / "config.yaml"),
        model_dir=str(model_dir),
        device=device,
        use_fp16=torch.cuda.is_available(),
        use_cuda_kernel=False,
        use_deepspeed=False,
    )
    free_emotion_model(engine)
    hold_stop(engine)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # IndexTTS's default three beams: a single beam made the pacing uneven from answer to
    # answer. With the emotion model freed, three beams peaked at 6.8 GB on a 59-word answer.
    engine.infer(
        spk_audio_prompt=str(args.reference_audio),
        text=text,
        output_path=str(args.output),
    )


if __name__ == "__main__":
    main()
