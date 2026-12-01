"""Local-only crop-condition demo; upload pixels stay in memory and are not saved."""

import argparse
import io
import json
from pathlib import Path
import threading
import time
from typing import Annotated, Literal

from condition_inference import ConditionPredictor
from finetune_conditions import answer_for
from finetune_crops import load_image
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware


HERE = Path(__file__).parent
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000


def decode_upload(data):
    if not data:
        raise HTTPException(400, "Choose a JPEG, PNG, or WebP photo.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "is_animated", False):
                raise HTTPException(400, "Use a still JPEG, PNG, or WebP image.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Resize the photo to at most 12 megapixels.")
            image.verify()
        return load_image(io.BytesIO(data))
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions are too large.")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "This photo could not be decoded. Try a different image.")


def create_app(predictor, release_id="condition-release-001", photo_check=None):
    app = FastAPI(title="CropLens local demo", version="0.1.0")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    gate = threading.Lock()
    app.state.inference_gate = gate
    app.state.photo_check = photo_check
    conditions = {}
    for label in predictor.labels:
        answer = answer_for(label)
        conditions.setdefault(answer["crop"], []).append(answer["condition"])
    app.mount("/static", StaticFiles(directory=HERE / "demo"), name="static")

    @app.get("/")
    def index():
        return FileResponse(HERE / "demo/index.html")

    @app.get("/health")
    def health():
        return {"status": "ready", "release": release_id, "model_version": predictor.version,
                "supported": [answer_for(label) for label in predictor.labels], "experimental": True,
                "photo_check": app.state.photo_check is not None, "requires_crop_confirmation": True}

    @app.post("/predict")
    async def predict(request: Request, x_crop: Annotated[Literal["Auto", "Rice", "Maize", "Cotton", "Wheat", "Sugarcane"] | None, Header()] = None):
        if not gate.acquire(blocking=False):
            raise HTTPException(429, "The model is busy. Try again in a moment.")
        try:
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > MAX_UPLOAD:
                    raise HTTPException(413, "Choose a photo smaller than 10 MiB.")
                data.extend(chunk)
            image = await run_in_threadpool(decode_upload, bytes(data))
            started = time.monotonic()
            crop = None if x_crop in (None, "Auto") else x_crop
            check = None

            def response(status, message, condition=None):
                return {"status": status, "message": message, "crop": crop, "condition": condition,
                        "needs_expert_review": True, "supported_conditions": conditions.get(crop, []),
                        "photo_check": check, "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                        "model_version": predictor.version, "experimental": True}

            if crop is not None and crop not in conditions:
                return response("unsupported-crop", f"You selected {crop}, which is not supported by this condition adapter. No condition prediction was made.")
            if app.state.photo_check is None:
                raise HTTPException(503, "The independent photo check is not configured. No condition prediction was made.")
            try:
                check = await run_in_threadpool(app.state.photo_check, bytes(data), None if x_crop in (None, "Auto") else x_crop)
            except Exception:
                raise HTTPException(503, "The independent photo check is unavailable. No condition prediction was made.")
            crop = x_crop if x_crop not in (None, "Auto") else check.get("identified_crop")

            if check["status"] == "not-a-plant" or (x_crop in (None, "Auto") and check["status"] != "passed") or (check["status"] == "unsupported-crop" and check.get("looks_like")):
                messages = {"not-a-plant": "No crop photo was identified. No condition prediction was made.",
                            "unsupported-crop": "This plant is outside the condition model's supported crops.",
                            "crop-unclear": "The crop could not be identified reliably. Upload a clearer photo showing the leaf and plant."}
                return response(check["status"], messages[check["status"]])
            if crop not in conditions:
                return response("unsupported-crop", f"{crop} is not supported by this condition adapter. No condition prediction was made.")
            if set(check.get("quality", [])) & {"blurred", "too-dark"}:
                return response("poor-photo", "The photo needs a clearer, close-up view before condition screening: " + ", ".join(check["quality"]) + ".")
            if x_crop in (None, "Auto"):
                return response("crop-confirmation-required", f"The photo check suggests {crop}, but grass crops can be confused. Confirm the crop using the selector before condition screening.")
            try:
                result = await run_in_threadpool(predictor.predict, image)
            except RuntimeError:
                raise HTTPException(503, "Inference failed. Check the local server and try again.")
            if result["label"] == "INVALID":
                raise HTTPException(502, "The model returned an invalid answer. Try another supported photo.")
            if result["answer"]["crop"] != crop:
                return response("model-disagreement", f"You selected {crop}, but the condition model chose {result['answer']['crop']}. No condition was returned.")
            message = "Possible condition among the adapter's known classes, using your confirmed crop; not a confirmed diagnosis. Other conditions may be absent from its training."
            if check.get("identified_crop") != crop:
                message += " The independent photo check could not verify your crop selection."
            if check.get("quality"):
                message += " Photo limitations: " + ", ".join(check["quality"]) + "."
            return response("screened", message, result["answer"]["condition"])
        finally:
            gate.release()

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=HERE / "reports/model-release-001.json")
    parser.add_argument("--port", type=int, default=9900)
    parser.add_argument("--photo-check-url", default="http://127.0.0.1:9988", help="Local CSA API providing the independent photo check")
    args = parser.parse_args()
    release = json.loads(args.release.read_text(encoding="utf-8"))
    adapter = Path(release["adapter"])
    if not adapter.is_absolute():
        adapter = HERE / adapter
    predictor = ConditionPredictor(adapter, release["adapter_sha256"])
    from photo_check_client import PhotoCheckClient
    import uvicorn
    uvicorn.run(create_app(predictor, release["release_id"], PhotoCheckClient(args.photo_check_url)), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
