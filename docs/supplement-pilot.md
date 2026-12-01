# Supplemental field-image pilot: condition-supplement-001

**User-testing correction:** the in-corpus gains below did not prevent forced predictions on rice/nonplants. Current testing requires crop confirmation and explicit abstention; see [guarded-screening.md](guarded-screening.md). Weights did not change in that application fix, and the percentages below are not arbitrary-photo reliability.

Completed **2026-11-23**. **Keep as the development candidate** under the predeclared [selection policy](../configs/supplement-selection-001.json). Saved adapter: `outputs/condition-supplement-001/adapter`. These are development-validation results, not new final-test results. The previous frozen release/demo remains separate.

## Data decisions

- Recovered the November 19 collection: 972 iNaturalist insect photos. An insect taxon does not establish the crop in a photo, so those crop–condition labels were not imported into this VLM experiment.
- Acquired the **Healthy** subset of the [Sugarcane Leaf Image Dataset, V1](https://data.mendeley.com/datasets/9twjtv92vk/1), by Sandip Thite, Yogesh Suryawanshi, Kailas Patil and Prawit Chumchu, DOI **10.17632/9twjtv92vk.1**, through [Project-AgML's Hugging Face reformat](https://huggingface.co/datasets/Project-AgML/sugarcane_leaf_disease_classification). Both the original author page and reformat declare **CC BY 4.0**. Pinned reformat revision: `84bf801a687632301c4d2e85bc98544a73bba6ca`.
- The original describes 7,134 images/12 classes; the reformat contains 6,748/11. This experiment maps only **Healthy → sugarcane_healthy**. BrownRust, Yellow Leaf and Viral Disease were not guessed to mean yellow rust or mosaic.
- Checked 287 filtered source images to obtain **160 accepted** and **127 exclusions**. Exact hashes and 256-bit dHash, including all eight flip/rotation orientations, were checked against **all original manifest rows** and earlier accepted images at a 32-bit threshold. Images were decoded, EXIF-oriented, stripped of metadata and saved as RGB JPEG quality 95. Per-image source IDs, original/cleaned hashes, credits, revision and exclusions are retained in [acquisition.json](../data/public-sugarcane-001/acquisition.json) and [manifest.csv](../data/public-sugarcane-001/manifest.csv).
- SHA-based development assignment gave **128 new training / 32 new validation images**. The source has no usable physical-leaf/collection-session grouping, so different views of one plant cannot be ruled out by perceptual hashing. This is not a geographically independent field test. Only spot-checks were visually reviewed; labels remain source annotations, not new expert diagnoses.
- Also investigated pinned PlantDoc gray leaf spot: **8 candidates accepted by image checks, 49 near-copy exclusions, 11 HTTP-404 exclusions**. Visual review found the only provisionally assigned validation image was a multi-crop/multi-disease collage with answer-bearing text. **The entire PlantDoc batch was excluded from training and scoring.** The earlier interrupted acquisition and completed acquisition are retained as evidence, not counted as two datasets. See [review.json](../data/public-plantdoc-002/review.json).

## Training and validation

Continued the previously selected rank-8 / LR 4e-4 adapter, rather than starting from the base model. New settings: **LR 1e-4, 400 AdamW steps, batch 4, seed 3407**, frozen vision encoder, BF16, language-side LoRA and assistant-only JSON targets. No additional LoRA module was stacked. Input parent fingerprints were recorded; finalization verified the parent stayed unchanged and candidate weights actually changed.

Training used the original **700** balanced replay photos plus **128** supplemental photos: **828 unique training images**, with uniform class sampling followed by uniform photo sampling within each class. This prevents the extra healthy examples from dominating all other conditions. The raw run's `counts` field describes the original 700/280 selection; `supplement_counts` records the added 128/32. The [summary's `actual_counts`](../reports/condition-supplement-001-summary.json) records the complete 828-image training set.

Before/after predictions used identical images, labels, prompt, greedy decoding and preprocessing. Normalized validation used square centre crops, 512 px / JPEG 85, then the standard 384 px cap. Cropping can remove relevant visual evidence; it is a robustness probe, not pure shortcut removal.

| Development protocol | Images | Reloaded parent accuracy | Candidate accuracy | Parent → candidate joint macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Original validation, 14 classes | 280 | 89.64% (251) | **96.07% (269)** | 0.8979 → **0.9605** |
| Same validation, size-normalized | 280 | 86.07% (241) | **88.93% (249)** | 0.8669 → **0.8902** |
| New-source healthy sugarcane only | 32 | 65.63% (21) | **100% (32)** | Not a 14-class benchmark |

The external set contains only one label; its accuracy measures healthy-sugarcane recognition, not disease sensitivity, healthy/diseased specificity, or general field accuracy. The raw report also includes a fixed-14-class F1 that assigns zero to the 13 absent classes; do not use it as an external aggregate. `supported_macro_f1` is 0.7925 → 1.0000 for the present healthy class.

Original validation had **20 corrected / 2 regressed** predictions; normalized validation had **21 corrected / 13 regressed**. Invalid answers fell **1 → 0** and **3 → 0**, respectively. Original-validation cotton aphid recall improved **60% → 100%**, sugarcane yellow rust **60% → 85%**; sugarcane red rot stayed **85%**, and cotton healthy fell **100% → 95%**. Each original class has only 20 validation examples.

The freshly reloaded parent's predictions differed on two images from its historical in-memory search evaluation (90.0% historical vs 89.64% now), with identical validation hashes/gold. The cause was not isolated. This comparison uses the freshly measured baseline rather than mixing historical scores with current results.

Training took **127.989 seconds**; preparation, before/after validation, training and saving took **611.557 seconds**, inside the external **1,200-second** deadline. Peak PyTorch allocated VRAM: **3.359 GiB**. This was one candidate and one seed; continued training, changed sampling and new photos all changed together, so the gain cannot be attributed solely to data acquisition.

## Verification and artifacts

- [Raw report](../reports/condition-supplement-001.json): config, fingerprints, raw predictions, full losses and metrics.
- [Recomputed selection summary](../reports/condition-supplement-001-summary.json): raw-output/metric checks, paired corrections/regressions, actual counts, candidate fingerprint and keep decision.
- [Independent saved-adapter validation](../reports/condition-supplement-001-reload.json): a separate process repeated **all 592 cases** (280 + 280 + 32), with **zero prediction changes** versus the in-memory candidate across all three protocols. No training occurred in that process.
- MLflow run: **`be21c3e616d24989a42b490c51b34dd2`**, existing local `croplens-conditions` experiment/store. Adapters, source snapshots, environment, 400 losses and protocol metrics were logged.
- A separate CLI process also returned `{"crop":"Sugarcane","condition":"healthy"}` on a supplemental example.
- Final verification: **73 unit tests passed**, `git diff --check` passed, MLflow run is `FINISHED`, and no acquisition/training/validation worker remains.
- No original manifest/splits or parent adapter were rewritten. The old final test was not scored again.

## Reproduce

From the CropLens root in the verified Ubuntu WSL environment; use fresh output names for new acquisitions/runs:

```bash
PYTHON="$HOME/croplens-venv/bin/python"
MANIFEST="/mnt/g/dr aamir/csa/ml/crop-disease/data/manifest.csv"
IMAGES="/mnt/g/dr aamir/csa/Aamir Ai  Project/Crop Disease Detection/dataset_filtered"

timeout --signal=TERM --kill-after=10s 600s env HF_HUB_DISABLE_XET=1 \
  "$PYTHON" acquire_supplement.py --manifest "$MANIFEST" \
  --output data/public-sugarcane-001 --source sugarcane --limit 160

timeout --signal=TERM --kill-after=10s 1200s env HF_HUB_OFFLINE=1 \
  "$PYTHON" finetune_conditions.py --manifest "$MANIFEST" \
  --pool data/pool-001/training_pool.csv --images "$IMAGES" \
  --config configs/condition-supplement-001.json \
  --initial-adapter outputs/condition-search-001/lr-high/training/adapter \
  --supplement data/public-sugarcane-001/manifest.csv --normalize-validation \
  --training-seconds 300 --mlflow-dir /home/user/croplens-mlflow \
  --output outputs/condition-supplement-001 --report reports/condition-supplement-001.json

"$PYTHON" score_supplement.py --report reports/condition-supplement-001.json \
  --adapter outputs/condition-supplement-001/adapter \
  --output reports/condition-supplement-001-summary.json

timeout --signal=TERM --kill-after=10s 600s env HF_HUB_OFFLINE=1 \
  "$PYTHON" verify_supplement_reload.py --report reports/condition-supplement-001.json \
  --adapter outputs/condition-supplement-001/adapter --images "$IMAGES" \
  --output reports/condition-supplement-001-reload.json
```

The manifest fingerprint used for this run includes the November 19 iNaturalist append, unlike the historical search manifest. Original replay/validation rows were matched against their existing hashes and assignments. Raw photos stay outside Git; acquiring them again requires network access and the pinned source.

## Next work

1. Obtain source-verified **diseased field images**, especially sugarcane red rot/yellow rust/mosaic and cotton aphid damage. Generic insect photos and broadly named rust/viral classes do not fill these gaps.
2. Confirm this candidate across seeds before a new release decision. Record remaining per-class regressions and confirm precision/recall on a richer external development set.
3. Collect a new independently grouped, expert-labelled final field holdout. The old final test has already been used historically; repeated evaluation on it cannot establish independent field reliability.

Unknown/nonplant rejection, treatment recommendations, rice coverage and public deployment remain separate work. This experiment does not establish them.

## Live testing investigation: reported repeated wheat predictions

On 2026-11-23 the user reported nearly all uploads returning Wheat; the supplied UI screenshot showed a filename beginning `rice-leaf-di…`. The displayed filename is not ground truth, but rice is explicitly outside the candidate's supported labels. The current decoder cannot return rice or unknown, so an unsupported rice photo can receive a misleading supported-crop answer.

Tested the actual running candidate endpoint on port 9901 with eight existing validation fixtures covering all four supported crops, both healthy and affected, then in reverse order. **16/16 responses matched the independently saved evaluation**, returned all four crops, and carried version `8a2dd00ca87e`. This did not reproduce a constant-Wheat output or cross-request stale result on those fixtures. It does not validate the user's external photos. Exact reproduction of their broader report is blocked on the original uploaded files, especially supported-crop photos that returned wheat; uploads are deliberately not retained by the service.

Live harness: `python probe_demo.py --images "/path/to/dataset_filtered" --output reports/live-probe-001.json` (use a fresh output name). Evidence: [live-probe-001.json](../reports/live-probe-001.json). No model/prompt or forced crop correction was applied from this investigation.
