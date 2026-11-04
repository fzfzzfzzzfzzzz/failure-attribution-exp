# Multi-Agent Failure Attribution — P0 / P1

This independent experiment directory implements public trajectory ingestion,
private offline labels, native Kev System One `choice` inference, and scoring.
The parent task document and all upstream data are preserved. P2–P5 are deferred;
no fine-tuning command is enabled. Actual status is in `reports/PROGRESS.md`.

## Reproduce data preparation (PowerShell)

```powershell
cd 'E:\科研\Failure Attribution\failure-attribution-exp'
uv venv .venv --python D:\Python\python.exe
uv pip install --python .venv/Scripts/python.exe -e '.[test]' huggingface-hub==0.36.0
.venv/Scripts/python.exe scripts/fetch_sources.py
.venv/Scripts/python.exe -m fa_exp.cli prepare-data --config configs/data.yaml
.venv/Scripts/python.exe -m fa_exp.cli validate-data --config configs/data.yaml
.venv/Scripts/python.exe -m pytest -q
```

`fetch_sources.py` records immutable upstream revisions, sizes and SHA256. Git HTTPS
failed on this machine; pinned codeload archives were used instead. Source archives
are extracted only into `vendor/`, never installed globally. The Pro text file is
75,566,568 bytes; embedded-image splits are deliberately not downloaded.

`prepare-data` refuses changes to an existing frozen manifest. Single-agent Pro
traces remain in an auxiliary split. Query groups shared with Who&When are
quarantined. All MacNet groups, including overlapping tasks from other frameworks,
are reserved as a framework holdout. No test label is used to make candidates,
compress context, select a prompt, or order options. Pro round-only annotations
remain sets of acceptable canonical steps; they are not invented exact turns.

## Runtime (WSL2 Debian, isolated Python 3.13)

The system CUDA driver is left unchanged. CUDA 12.4 Torch 2.6.0 was selected for
driver 551.61. `scripts/setup_kev_wsl.sh` installs upstream Kev into `.venv-kev-wsl`.
The exact successful package versions are saved in
`results/environment/requirements-kev-wsl.lock.txt` when setup succeeds.

```powershell
.venv/Scripts/python.exe scripts/fetch_models.py
# If full-file transfers stall, the verified range fallback can resume weights:
.venv/Scripts/python.exe scripts/download_ranges.py
wsl -d Debian -- bash '/mnt/e/科研/Failure Attribution/failure-attribution-exp/scripts/setup_kev_wsl.sh'
wsl -d Debian -- '/mnt/e/科研/Failure Attribution/failure-attribution-exp/.venv-kev-wsl/bin/python' '/mnt/e/科研/Failure Attribution/failure-attribution-exp/scripts/serve_kev.py' --device cuda --port 8009
```

The serving wrapper calls the unmodified pinned `kev.serve` implementation. It adds
single-request timing, CUDA synchronization, peak allocated/reserved VRAM, checksum
checks and a Linux Landlock file-read policy. It does not replace the native pointer
head with chat generation. Default BF16, no CUDA graphs, no fused optional kernels,
no prefix cache, single concurrency. These choices are recorded and do not claim
parity with a different kernel/precision environment.

The read allowlist denies native-code as well as Python reads of raw benchmark
files and private labels in the inference worker/server. Windows dry runs use a
Python audit guard; actual P1 requires the WSL kernel policy. Ingestion and report
commands are separate processes and may read labels for offline validation/scoring.

## Actual inference commands (requires a running service)

```powershell
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split dev --limit 20
.venv/Scripts/python.exe -m fa_exp.cli report --results results/p1_dev_v1_n20
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split dev --limit 100
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_dev_v2.yaml --split dev --limit 100
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_dev_v3.yaml --split dev --limit 100
# Score each of the three dev100 result directories before freeze-prompt.
.venv/Scripts/python.exe -m fa_exp.cli freeze-prompt --config configs/p1_kev_zeroshot.yaml --smoke-results results/p1_dev_v1_n20 --dev-results results/p1_dev_v1_n100 results/p1_dev_v2_n100 results/p1_dev_v3_n100
# If v2/v3 wins, use that exact config in freeze-prompt and the commands below.
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split ww_locked --resume
.venv/Scripts/python.exe -m fa_exp.cli report --results results/p1_ww_locked_v1
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split ww_locked --order-seed 42
.venv/Scripts/python.exe -m fa_exp.cli run --config configs/p1_kev_zeroshot.yaml --split ww_locked --order-seed 43
```

Dev sampling is deterministic framework round-robin, ordered within each framework
by a seed-42 hash. The 20-trace set is a prefix of the 100-trace set. Only Pro-dev
joint accuracy selects among three predeclared prompts; ties select v1, then v2,
then v3. The test command refuses to run until the smoke, all three 100-dev runs,
and an immutable prompt freeze exist. A failed environment startup produces no
fabricated per-trace predictions. Resume rejects changed configs, trace data or
option order and never recounts prior IDs. Inference errors are not silently retried.

Use `--dry-run` to check token budgets without calling Kev. This writes
`input_audit.jsonl`, never `predictions.jsonl`, and the scorer refuses to treat it
as a model experiment. Dry-run latency is preprocessing time only.

## Outputs and interpretation

- Public: `data/processed/traces.jsonl` and `step_mapping.jsonl`.
- Private: `data/private_labels/labels.jsonl`, never passed to a model.
- Frozen splits and provenance: `data/splits/`.
- Actual model results: `results/p1_*/predictions.jsonl`, requests and full native
  responses; offline `metrics.json`, `runtime.csv`, `cases_top_errors.csv`, report.
- Data and blockers: `reports/DATA_AUDIT.md`, `P1_ZERO_SHOT.md`, `FAILURE_CASES.md`.

The main prediction is one step and its actual executing agent. The original
dataset has some separately annotated agent/step pairs that conflict with that
association. Original labels, messages and denominators are preserved; this can
make Step correct while Agent/Joint is wrong. Original benchmark indices are
zero-based; canonical IDs are one-based `s0001` etc. No per-label index shift is made.

All accuracy claims must come from actual `predictions.jsonl` scored against the
frozen labels. Literature results, transport tests, synthetic unit tests and dry
runs are not Kev accuracy results. No task-recovery improvement is inferred from
localization accuracy.
