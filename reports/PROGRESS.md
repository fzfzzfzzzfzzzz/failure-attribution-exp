# P0 / P1 progress

Updated 2026-11-04 (Asia/Shanghai). Work in progress; **P1 not completed**.

## Completed and actually verified

- Independent project and environments; parent project document untouched.
- Pinned official Who&When source: 184 traces (58 handcrafted / 126 generated).
- Pinned Pro text: 6,257 traces; 2,668 multi-agent, 3,589 auxiliary single-agent.
- Canonical public traces and source-coordinate mappings, separate private labels.
- Frozen Pro groups: train 1,914 / dev 229 / test 234 / framework holdout 279 /
  original-task overlap quarantine 12. No multi-agent mapping exclusions.
- Original 184 input audit: 134 full within 8K, 50 compressed, no exclusions;
  input lengths 969–8,177 tokens after compression. This is **not inference**.
- Python tests and native Linux Landlock denial probe; see environment logs.

## In progress / not completed

- WSL Kev/CUDA dependency installation and verified model downloads.
- Actual native System One model startup and non-test inference smoke.
- 20 Pro-dev actual predictions, three 100-dev comparisons, prompt freeze.
- Original 184 actual predictions, option-order supplements, accuracy/runtime/VRAM.

## Observed issues

- RTX 3070 Laptop: 8 GiB total, roughly 5.5 GiB initially free. BF16 model capacity
  must be measured; no 4-bit/GGUF/vLLM compatibility is assumed.
- Git HTTPS connection failed; pinned official codeload archives succeeded.
- Official Torch index redirected NVIDIA dependencies to a timing-out mirror;
  direct official Torch wheel plus PyPI and verified range transports are tried.
- Original labels contain 24 conflicting agent/step associations (21 handcrafted,
  3 generated). They are retained and disclosed, not corrected.

## Next

Finish runtime, attempt native GPU loading, then a bounded CPU fallback if needed.
Only after real dev validation can the locked test gate open. P2–P5 remain deferred.
Reproduction commands are in `README.md`.
