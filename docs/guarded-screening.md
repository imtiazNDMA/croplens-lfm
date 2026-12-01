# Confirmed-crop screening: fixing forced out-of-scope predictions

2026-11-23. Current local testing: **http://localhost:9901**. CropLens's weights remain `8a2dd00ca87e`; this is an inference/application fix, not a new training result.

## Reproduced failure and rejected approach

`probe_scope.py` posted three existing validation rice photos and a generated blue square to the actual service. Before the fix, all four received a condition: Wheat/powdery mildew, Maize/common rust, Wheat/powdery mildew and Maize/healthy. Evidence: [scope-before-001.json](../reports/scope-before-001.json). These inputs were outside the 14-class adapter's supported task, but neither its prompt nor response contract had an abstention path.

An independent photo check alone was **not** sufficient. The existing local Qwen photo-check model also misidentified two close-up rice photos. A strict crop-agreement gate then withheld 10/16 supported-fixture requests, including both cotton examples. Those unsuccessful trials are retained in [scope-after-001.json](../reports/scope-after-001.json) and [live-probe-guarded-001.json](../reports/live-probe-guarded-001.json). Do not claim a second VLM fixes crop recognition.

## Current contract

- **Identify crop / Auto only suggests a crop. It never returns a condition.** The reader must confirm the actual crop before screening. Suggestions can be wrong, especially between grasses.
- A confirmed **Rice** selection is explicitly unsupported by the CropLens condition adapter and never reaches condition inference. The portal's separate rice specialist classifier remains available after the reader selects Rice.
- The independent photo check reuses the portal's existing `/api/crop-classification/check` route and local model gateway. Photos stay on the local network; no provider SDK or new dependency was added. Its failure produces 503, not an unguarded fallback. Nonplant inputs and severe blur/darkness are withheld.
- Once a reader confirms a supported crop, that selection supplies context. An inconclusive crop suggestion does not override it or needlessly disable all cotton/wheat screening. A named unsupported plant is withheld; unresolved crop identity is explicitly flagged in the returned message. This depends on the reader selecting the actual crop and does not establish independent crop verification.
- The condition adapter still makes its own prediction. If its predicted crop differs from the reader's selection, the service returns `model-disagreement` with **no condition**. The code does not rewrite a Wheat prediction into Cotton or invent a confidence score.
- Every returned condition is a **conditional hypothesis among known classes**, not a diagnosis. Coverage is displayed next to the result. Wheat still supports only healthy and powdery mildew; unrelated wheat diseases cannot be assessed. The check does not reliably reject an unseen disease on an otherwise supported crop.
- Responses include `status`, `message`, nullable `crop`/`condition`, `supported_conditions`, `photo_check`, `needs_expert_review`, elapsed time and model version. `X-Crop` accepts Auto or one of the five portal crops. Existing closed-set CLI/evaluation code is unchanged.

The portal likewise no longer derives Auto crop routing from CropLens's disease-class output. Auto returns only the independent photo suggestion and asks for confirmation. Manual screening checks nonplant/unusable inputs, uses the confirmed crop, and explicitly warns if the photo suggestion disagrees. CropLens is a second opinion, not a crop selector. Conditions absent from its training are not displayed as comparable model disagreement.

The main classifier's percentages now appear once in its ranked list, with their meaning explained: class scores, not affected leaf area or CropLens confidence. Review reasons distinguish a low leading score, model disagreement, image quality and crop mismatch. Empty/withheld responses show their reason, with no disease heading or treatment guidance.

## Verification

- **80 CropLens unit tests passed.** Coverage includes absent/failed photo checks, nonplants, Rice, unclear/unsupported crops, crop confirmation, severe image problems, model-crop disagreement, local-only photo targets and malformed check responses.
- **39 targeted portal tests passed**, including independent-vs-closed-set routing, confirmed crop forwarding, scope-incompatible second opinions, response validation and explicit review reasons.
- **5 browser tests passed:** four portal UI scenarios and one live-GPU upload flow that rejects Rice and screens a confirmed Maize gray-leaf-spot fixture. Tests using fixture servers explicitly disable live photo/model services.
- **16/16 sequential/reversed supported-fixture uploads** with confirmed crops matched the saved adapter's recorded predictions, covering all four crops; zero withheld in the final policy. Evidence: [live-probe-guarded-002.json](../reports/live-probe-guarded-002.json). These are eight known validation fixtures repeated, not a field-accuracy estimate.
- The scope regression passed **7 requests / 4 distinct inputs**: Auto rice uploads without a condition, each explicit Rice selection returning unsupported, and the nonplant square without a condition. Evidence: [scope-after-003.json](../reports/scope-after-003.json). Automatic crop-name correctness is deliberately not claimed when the check is unsure/wrong.
- Portal production build passed. Lint completed with existing unrelated warnings. No retraining, new final-test scoring, weight changes or public deployment occurred.

One live-browser run overlapped the 16-request probe and correctly received HTTP 429 from the single-inference lock. Re-running the browser test without concurrent live requests passed; the service retains its busy protection rather than silently queueing GPU work.

## Running locally

The CSA API must be available with the existing local photo-check model enabled (`CSA_PHOTO_CHECK=1`); its CropLens URL is `http://127.0.0.1:9901`. The portal launcher computes the WSL host gateway for its photo-check URL. The currently running service is managed as the transient user unit `croplens-guarded.service` in Ubuntu WSL.

From the CropLens directory in WSL, to start a separate foreground instance after stopping the managed one:

```bash
systemctl --user stop croplens-guarded.service
HF_HUB_OFFLINE=1 "$HOME/croplens-venv/bin/python" serve_demo.py \
  --release reports/demo-supplement-001.json --port 9901 \
  --photo-check-url "http://$(ip route show default | cut -d' ' -f3):9988"
```

The explicit WSL gateway is needed here because Windows's API port is not available at WSL's `127.0.0.1`. On a native same-host deployment, `--photo-check-url http://127.0.0.1:9988` is appropriate.

## Remaining model work

This fixes forced automatic condition assignment and its misleading UI, **not arbitrary-photo generalization**. The next model experiment needs independently sourced diseased field photos, healthy rice before adding rice disease labels, broader wheat conditions, labelled unknown/nonplant cases and source-grouped evaluation that reports wrong accepted answers **and coverage**. The original 96.07% development figure is not evidence of those capabilities and should not be presented as field reliability.
