import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys, os
os.environ["PYTHONUTF8"] = "1"
from pathlib import Path
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
    print(f"  • sys.path[0]:    {sys.path[0]}")
import globals

def resolve_dtype(value):
    """Converts a string like 'torch.float16' or 'float16' into a torch.dtype object."""
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("torch."):
            value = value.split(".", 1)[1]
        if hasattr(torch, value):
            return getattr(torch, value)
    raise ValueError(f"Unknown dtype: {value}")

def load_model():
    """Load the tokenizer and model."""
    print(f"Loading model: {globals.LLM_MODEL} ...")
    dtype = resolve_dtype(globals.DTYPE)

    tokenizer = AutoTokenizer.from_pretrained(globals.LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        globals.LLM_MODEL,
        torch_dtype=dtype,
        device_map=globals.DEVICE_MAP,
    )

    if globals.EVAL_MODE:
        model.eval()
        print("Model set to evaluation mode.")

    # --- GPU verification ---
    if torch.cuda.is_available():
        has_gpu_layer = any(param.device.type == "cuda" for param in model.parameters())
        if has_gpu_layer:
            print(f"Model loaded on GPU (dtype={dtype})")
        else:
            print("CUDA is available, but model appears to be on CPU only.")
    else:
        print("CUDA not available — model running on CPU.")

    print("Model successfully loaded.")
    return tokenizer, model

def generate_text(prompt: str, temperature: float = globals.TEMPERATURE, max_tokens: int = globals.MAX_TOKENS):
    """Generate text using the local model."""
    tokenizer, model = load_model()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_tokens,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=(temperature > 0),
        temperature=temperature,
    )

    with torch.no_grad():
        outputs = model.generate(**gen_kwargs)

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    result = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return result.strip()

if __name__ == "__main__":
    prompt = "Write a short poem about the ocean."
    print("\nPrompt:", prompt)
    print("Response:", generate_text(prompt))