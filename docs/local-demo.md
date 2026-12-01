# Frozen model: held-out results and local demo

Historical release completed 2026-11-13. **Current testing moved to http://localhost:9901 with a confirmed-crop workflow**; see [current contract, verification and restart instructions](guarded-screening.md). The held-out numbers below remain historical. MLflow remains at http://localhost:5000.

## Held-out evaluation

The selected rank-8 / LR 4e-4 adapter was frozen before evaluating all **1,039 supported test images**. Weights, processor, tokenizer and config SHA-256 values are saved in [model-release-001.json](../reports/model-release-001.json). Neither model training nor reselection occurred after seeing these results.

| Test protocol | Exact crop–condition accuracy | Joint macro F1 | Crop accuracy | Invalid answers |
| --- | ---: | ---: | ---: | ---: |
| Original images, standard inference preprocessing | **90.18%** | **0.8783** | 97.79% | 2 |
| Same images: square centre crop, 512 px, JPEG 85, then standard preprocessing | **82.29%** | **0.8226** | 91.63% | 5 |

Evaluation took **770.22 seconds** including preparation and both passes, under a 1,200-second cap. Full predictions, per-class recalls and confusion matrices: [heldout-condition-001.json](../reports/heldout-condition-001.json). MLflow run: `1ec0ad3476c44c58b98f75de2183b3c2`, tagged `final_test`.

This is the existing source-project holdout, previously used for other models, not independent field data. The normalized score drop is material: source/shape shortcuts may contribute, and centre cropping can also remove relevant visual evidence. Original-image cotton aphid recall was only 56.25%; sugarcane yellow rust was 63.51%. Do not describe aggregate accuracy as reliable field diagnosis.

## Historical local deployment (superseded)

The browser page uploads an image to FastAPI; the model is loaded once on the local GPU. A shared inference implementation serves CLI, evaluation, and HTTP requests. Startup checks the exact adapter fingerprint against the frozen release. The service binds only to `127.0.0.1`.

The original launch command is retained for historical context. For current testing/restart, use [the guarded service instructions](guarded-screening.md#running-locally), which include the required independent photo-check API:

```bash
HF_HUB_OFFLINE=1 "$HOME/croplens-venv/bin/python" serve_demo.py \
  --release reports/model-release-001.json --port 9900
```

Open http://localhost:9900; API documentation is at http://localhost:9900/docs. `/health` reports the model version and supported labels. `/predict` accepts the raw bytes of a still JPEG, PNG, or WebP image, not multipart form data.

Uploads were originally limited to 10 MiB and 25 megapixels; the current service uses **12 megapixels** to match the portal's check boundary. Uploads remain memory-only. A single-inference lock prevents concurrent GPU requests; a busy model returns 429. Invalid model output returns an error rather than a fabricated prediction. Host checks restrict access to localhost/127.0.0.1.

Live smoke check: root and health returned HTTP 200; a real JPEG posted to `/predict` returned `{"crop":"Cotton","condition":"aphid"}`, model version `f0053bbd44d8`, and 2,915.5 ms inference for the first request. This includes first-generation warmup and is not a steady-state latency benchmark. Backend tests cover uploads, corrupt/oversized requests, busy GPU, invalid output, and host handling; browser JavaScript passed Node's syntax check.

The UI explicitly identifies this as experimental closed-set screening. It cannot reject unknown plants/conditions, confirm a biological cause, or recommend treatments. Public hosting, field validation, and artifact redistribution rights remain open. No weights or photos were uploaded to a public service.

Historical release checks: all **67 unit tests passed**, JavaScript syntax and whitespace checks passed, and the running demo's health endpoint returned HTTP 200 after verification. Before the December 1 publication commits, the expanded suite passed **81 tests**, JavaScript syntax passed, and `pip check` found no broken requirements. The current three-seed development results are recorded separately in [seed-confirmation.md](seed-confirmation.md).
