"""Score the frozen answers with the local NVFP4 judge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen3.6-35B-A3B-NVFP4"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:1919/v1")
    parser.add_argument("--verify-only", action="store_true", help="Check bundle files offline")
    args = parser.parse_args()
    for name, digest in json.loads((ROOT / "checksums.json").read_text()).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            parser.exit(1, f"Checksum mismatch for {name}\n")
    data = ROOT / "results.json"
    rows = json.loads(data.read_bytes())
    if len({r["id"] for r in rows}) != 70 or len(rows) != 70 or any(set(r["answers"]) != {"A","B"} for r in rows):
        parser.exit(1, "Expected 70 complete pairs.\n")
    print("Verified 70 questions and 140 frozen answers.", flush=True)
    if args.verify_only:
        return
    url = args.url.rstrip("/")
    spec = urllib.parse.urlsplit(url)
    if spec.scheme != "http" or spec.hostname not in {"127.0.0.1","localhost","::1"} or spec.path != "/v1" or spec.username or spec.password or spec.query or spec.fragment:
        parser.error("Use a loopback HTTP /v1 endpoint")
    env = {k:v for k,v in os.environ.items() if k.lower() not in {"http_proxy","https_proxy","all_proxy","openai_api_key","openai_api","openai_base_url"}}
    env["NO_PROXY"] = "*"
    env.setdefault("QWEN_API_KEY","local")
    import httpx,openai
    with httpx.Client(trust_env=False,follow_redirects=False,timeout=120) as transport:
        client=openai.OpenAI(api_key=env["QWEN_API_KEY"],base_url=url,http_client=transport)
        if MODEL not in {m.id for m in client.models.list().data}:
            parser.exit(1,f"Local server must serve {MODEL}.\n")
        reply=client.chat.completions.create(model=MODEL,messages=[{"role":"user","content":"Reply with OK."}],temperature=0,top_p=1,max_tokens=64,extra_body={"chat_template_kwargs":{"enable_thinking":False}})
        message=reply.choices[0].message
        if not (message.content or "").strip() or "<think>" in message.content or getattr(message,"reasoning_content",None) or getattr(message,"reasoning",None):
            parser.exit(1,"The local test requires a visible response with thinking disabled.\n")
    output=ROOT/"qwen-absolute"
    subprocess.run([sys.executable,"-m","eval.judge_absolute",str(data),"--out-dir",str(output),"--base-url",url,
                    "--model",MODEL,"--api-key-env","QWEN_API_KEY","--no-reasoning-model","--no-json-mode",
                    "--disable-thinking","--temperature","0","--top-p","1","--max-tokens","8000","--evidence-limit","0"],
                   cwd=ROOT/"service",env=env,check=True)
    print("Qwen judgments saved in",output)

if __name__ == "__main__":
    main()
