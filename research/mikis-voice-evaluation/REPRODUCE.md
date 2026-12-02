# Reproducing the CPU voice comparison

The sibling `audio-cpu` directory contains the frozen eight-step benchmark, its six WAVs, `summary.json`, its model manifest, the Greek ASR normalizer, and the original conditioning clip. The corresponding evaluation package includes the baseline generation and audit scripts. The tuning scripts expect the same sibling layout. `references.json` identifies the recorded speech intervals and their roles. See `asset-audit.json` for the local extraction checks.

Use OmniVoice 0.2.1, PyTorch and torchaudio 2.8.0 CPU, NumPy, SoundFile, ONNX Runtime, and FFmpeg. Use faster-whisper 1.2.1 and the pinned Whisper checkpoints. The take selection script needs the PyTorch and faster-whisper packages in one environment. Model locations are `../audio-cpu/models`, `../audio-cpu/audit-asr-model`, `validator-asr-model`, `speaker-model`, and `wavlm-model`. Model IDs, revisions and speaker-encoder weight digests are recorded in the baseline manifest and the JSON scores. `improve.py` disables CUDA and loads local models.

## Synthesis

Run each command as a separate process. The four experiments here used the same six frozen input records and different subsets of IDs. The BF16 and int8 pilots stopped at the completed records shown below. The run manifests capture the exact inference settings and generated audio digests. The archival reference and its normalized transcript are the inputs used by the ERT arm.

```bash
python improve.py --name prepared16 --steps 16 --ids test-interview-host
python improve.py --name int8-prepared16 --steps 16 --int8 --reference-text-file reference-transcript.txt --ids test-interview-host cal-diary-kypseli test-posthumous-concert
python improve.py --name fp32-prepared16 --steps 16 --fp32 --reference-text-file reference-transcript.txt --ids test-interview-host test-lyrics-partial test-ap-essay
python improve.py --name ert-reference12 --steps 12 --threads 2 --segment-words 14 --fp32 --reference real/ert-monogram-1.wav --reference-text-file ert-reference-transcript.txt --ids test-interview-host cal-diary-kypseli
```

## Scoring and report

```bash
python select_takes.py prepared16 fp32-prepared16
for run in prepared16 int8-prepared16 fp32-prepared16 ert-reference12 selected-takes; do
  python score_wer.py "$run"
done
python speaker_probe.py --model wespeaker prepared16 int8-prepared16 fp32-prepared16 ert-reference12 selected-takes
python speaker_probe.py --model wavlm prepared16 int8-prepared16 fp32-prepared16 ert-reference12 selected-takes
python make_report.py
python chart.py
python make_listening.py
```

The report and chart can also be regenerated directly from the saved scores. The experimental runs shared CPU time, so controlled latency comparisons should use isolated runs on the target machine. The source recordings are described in the manifest. The local listening page contains short excerpts for direct comparison.
