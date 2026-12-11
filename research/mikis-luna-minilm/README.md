# Local Qwen judge for Mikis

This bundle scores the 140 saved Luna answers. Unzip it into a new folder. The client runs on Windows or Linux with Python 3.10+ and a local OpenAI-compatible Qwen server. The server requires compatible NVIDIA hardware and an NVFP4-capable vLLM installation. On Windows, the server can run in WSL2 when its loopback port is accessible to the client.

1. From the extracted folder run `python run_qwen.py --verify-only`. This offline check requires only Python.
2. In your Python environment run `python -m pip install -r requirements.txt`.
3. Start the server in its own terminal and leave it running.

   ```bash
   vllm serve nvidia/Qwen3.6-35B-A3B-NVFP4 --served-model-name Qwen3.6-35B-A3B-NVFP4 --host 127.0.0.1 --port 1919
   ```

4. In the bundle folder run `python run_qwen.py`. For a different local port use `--url http://127.0.0.1:PORT/v1`. Set `QWEN_API_KEY` only if you configured authentication on that server.
5. The judge checkpoints each answer. Rerun the same command after an interruption. Return the final `judged_absolute_*.json` in `qwen-absolute/` (the file containing the item-level judgments).

The local settings follow Fred's NVFP4 absolute judge, with temperature 0, top-p 1, hidden thinking disabled, prompt-enforced JSON, 8,000 maximum output tokens and all packed evidence. The attached Hibiki evaluator selects its Mikis-specific context and rubric for Greek mixed-source evidence. Both Luna and Qwen evaluate the same frozen answers. The seven dimensions, answerable/control applicability, and separate judgment for each answer follow the paper. The original paper identifies the checkpoint by model name and precision. For reproducibility, record your weights revision, vLLM version and hardware alongside the judgments. The client tests the served ID and thinking behavior. Only the server operator can verify the underlying weights. The previous Ollama Q4_K_M model is a separate quantization.

## Reproduce the analysis from a checkout

Use the Service Python environment for the analysis and generation scripts. Run these commands from this research directory. Substitute paths to your saved inputs.

```bash
python analyze_reference.py --initialization INIT_DIR --build-turns style_build.jsonl --interview interview.txt --inventory inventory.json --out analysis
python generate_pairs.py --findings analysis/findings.json --bundle mikis-70-question-evaluation.zip --out evaluation
python bundle_qwen.py evaluation/results.json mikis-qwen-local.zip
```

The first command is offline. INIT_DIR is the extracted December Luna initialization archive. The build turns, interview transcript and Greek function-word inventory come from the frozen Greek preparation. Generation uses the frozen source archive in the matching checkout and the paid OpenAI API. It supports checkpoint resume. A fresh generation may produce different answers. The bundle command accepts the original frozen results by digest so the local judge scores the same answers as the cloud judge.

## December Luna measurements

| Measure | Fixed style controls | Bare |
| --- | ---: | ---: |
| Answerable refusals | 53/60 | 52/60 |
| Zero-coverage refusals | 10/10 | 10/10 |
| Faithfulness | 0.8554 (7 items) | 0.7570 (8 items) |
| Factual precision | 0.0918 (7 items) | 0.2781 (8 items) |
| Factual recall | 0.0306 (60 items) | 0.0431 (60 items) |

MiniLM retrieval placed a qualifying quotation in 2 of 60 answerable prompts. Mean retriever claim recall was 0.0403. Luna scored all 140 answers on the absolute rubric. In blinded comparison, 61 answer pairs were identical. Of the nine differing pairs, Luna preferred fixed controls three times and bare five times, with one tie. The local NVFP4 Qwen result is pending.
