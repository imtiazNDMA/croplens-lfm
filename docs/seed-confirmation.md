# Supplemental candidate: three-seed confirmation

## Status — 2026-12-01

**Completed. Both additional seeds passed the predeclared development guardrails**, and independent reloads reproduced every prediction. Training began after the user confirmed the GPU was free and a fresh check showed 42,658 MiB free / 5% utilization. No release promotion or deployment occurred.

The completed `condition-supplement-001` run (seed 3407) is the first seed. Two additional runs use seeds **42** and **2026**, each starting from the same frozen `condition-search-001/lr-high/training/adapter`, not from the supplemental winner or each other. This measures variability of continued training from one fixed parent, not variability of the entire base-to-adapter pipeline.

## Fixed comparison and budget

- `data_seed: 3407` fixes photo selection while `seed` changes training randomness. Historical configs without `data_seed` retain their previous behavior.
- Preflight verified both new configs select exactly the saved historical **828 training / 280 original validation / 32 new-source validation** rows, in the same order, including labels and hashes. Supplemental image verification and frozen-parent fingerprints passed.
- Keep the 14 classes, 400 steps, batch 4, LR 1e-4, rank 8, sampling, prompt and preprocessing unchanged.
- Evaluate original, normalized and new-source development protocols before/after every run. Do not score the old final test again.
- Run sequentially: at most two additional training trials, **300 seconds training / 1,200 seconds total per trial**, plus at most 600 seconds for each independent reload verification. No automatic restarts. Stop on any failure and investigate before the second run.
- Apply the existing `supplement-selection-001.json` metric guardrails separately to each seed. Its original one-trial budget describes the completed pilot; this document authorizes only the two bounded confirmation trials. Report every seed plus mean, sample standard deviation and range for accuracy and macro F1; do not select the best seed to disguise regressions.
- If either new seed fails the guardrails, record confirmation as inconclusive/failed rather than promoting the candidate. Passing supports development reproducibility only: independently grouped disease field validation remains outstanding. No automatic deployment.

## Results

| Seed | Original accuracy / macro F1 | Normalized accuracy / macro F1 | Healthy-only accuracy |
| --- | --- | --- | --- |
| 3407 (previous pilot) | 96.07% / 0.9605 | 88.93% / 0.8902 | 32/32 (100%) |
| 42 | 95.36% / 0.9536 | 91.07% / 0.9132 | 32/32 (100%) |
| 2026 | 92.14% / 0.9191 | 88.21% / 0.8785 | 31/32 (96.88%) |
| Mean ± sample SD | **94.52% ± 2.09 pp / 0.9444 ± 0.0222** | **89.40% ± 1.49 pp / 0.8940 ± 0.0176** | **98.96% ± 1.80 pp** |

The matched parent scored 89.64% / 0.8979 on original validation, 86.07% / 0.8669 on normalized validation, and 21/32 (65.63%) on the healthy-only set. Every seed improved those aggregate guardrails. Original accuracy ranges from 92.14% to 96.07%; normalized accuracy ranges from 88.21% to 91.07%. Seed SD is not a confidence interval for field accuracy, and these are repeated evaluations of the same photos, not independent new datasets.

**Important instability:** original healthy-sugarcane recall is 100%, 90%, and **50%** for seeds 3407/42/2026; normalized recall is 85%, 65%, and **30%**. Each original class has only 20 validation photos. The high healthy-only new-source score does not resolve these original-source failures. Seed 42 has 5 original / 9 normalized regressions relative to the parent; seed 2026 has 9 / 18. Each new seed also has one invalid normalized answer. Aggregate improvement is reproducible, but class-level robustness remains unresolved.

Verification independently checked identical training/validation row records, fixed config/environment, input/supplement hashes, unchanged parent fingerprints and identical before predictions. Raw answers reproduced reported metrics. All three reload artifacts match their training-report hashes and current adapter fingerprints; all **1,776 saved-adapter predictions** (592 per seed, including the historical reload) match in-memory answers exactly. All three MLflow runs are `FINISHED`, and no training/verification worker remains.

New training took 117.272 s (seed 42) and 119.080 s (2026); full training/evaluation runs took 585.605 s and 581.234 s, respectively. Peak allocated VRAM was 3.361 / 3.381 GiB. Both completed within their existing training and whole-run caps. Independent reload checks also completed within their 600-second caps.

Artifacts: [aggregate summary](../reports/condition-supplement-seeds-001.json), [seed 42 decision](../reports/condition-supplement-seed-42-summary.json), [seed 2026 decision](../reports/condition-supplement-seed-2026-summary.json). Raw and reload reports use the corresponding run names. MLflow IDs: `962bf6e445b94217a67019e153633929` and `d1b4b7b82450432a9a2288774cf7896f`.

**Decision:** seed confirmation passes the declared aggregate development guardrails. Keep the existing development candidate; do not switch to whichever seed wins a particular protocol. Prioritize source-diverse healthy/diseased sugarcane examples, inspect the healthy-class regressions, and obtain an independently grouped, expert-labelled field holdout before a release decision. No old final-test scoring or public deployment was performed.

## Commands used

Run from the CropLens root in Ubuntu WSL. Execute one seed at a time and inspect its report before proceeding. The commands require fresh output/report names; never overwrite a completed run.

```bash
PYTHON="$HOME/croplens-venv/bin/python"
MANIFEST="/mnt/g/dr aamir/csa/ml/crop-disease/data/manifest.csv"
IMAGES="/mnt/g/dr aamir/csa/Aamir Ai  Project/Crop Disease Detection/dataset_filtered"
SEED=42  # Run 2026 only after the first run and its checks pass.
RUN="condition-supplement-seed-$SEED"

timeout --signal=TERM --kill-after=10s 1200s env HF_HUB_OFFLINE=1 \
  "$PYTHON" finetune_conditions.py --manifest "$MANIFEST" \
  --pool data/pool-001/training_pool.csv --images "$IMAGES" \
  --config "configs/$RUN.json" \
  --initial-adapter outputs/condition-search-001/lr-high/training/adapter \
  --supplement data/public-sugarcane-001/manifest.csv --normalize-validation \
  --training-seconds 300 --mlflow-dir /home/user/croplens-mlflow \
  --output "outputs/$RUN" --report "reports/$RUN.json"

# Only after training succeeds:
"$PYTHON" score_supplement.py --report "reports/$RUN.json" \
  --adapter "outputs/$RUN/adapter" --output "reports/$RUN-summary.json"

timeout --signal=TERM --kill-after=10s 600s env HF_HUB_OFFLINE=1 \
  "$PYTHON" verify_supplement_reload.py --report "reports/$RUN.json" \
  --adapter "outputs/$RUN/adapter" --images "$IMAGES" \
  --output "reports/$RUN-reload.json"
```

After both runs, verify matched image identities across all three reports, recompute scores from raw answers, require reload agreement, and record aggregate metrics and per-class regressions before deciding the next experiment.

## Preparation checks

- Full unit suite: **81 tests passed**, including fixed-data/different-training-seed regression coverage.
- Real-data preflight: both new configurations exactly match historical subsets; supplemental image/hash checks and parent-adapter fingerprints passed.
- These checks preceded training; the results above were subsequently recorded after the GPU became available.
