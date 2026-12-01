"""Reuse the portal's independent, local photo check; never infer crop identity from condition labels."""

import ipaddress
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel


class PhotoOutcome(BaseModel):
    status: Literal["passed", "not-a-plant", "unsupported-crop", "crop-unclear"]
    identified_crop: Literal["Rice", "Maize", "Cotton", "Wheat", "Sugarcane"] | None = None
    looks_like: str | None = None
    crop_mismatch: bool = False
    quality: list[Literal["blurred", "too-dark", "not-close-up", "several-leaves"]] = []


class PhotoCheckClient:
    def __init__(self, url, client=None):
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
            raise ValueError("Use a local photo-check URL without credentials")
        if parsed.hostname != "localhost":
            try:
                address = ipaddress.ip_address(parsed.hostname)
            except ValueError:
                raise ValueError("Photo-check address must be localhost or a private IP") from None
            if not (address.is_private or address.is_loopback):
                raise ValueError("Photo uploads must stay on the local network")
        self.url = url.rstrip("/") + "/api/crop-classification/check"
        self.client = client or httpx.Client(timeout=70, trust_env=False)

    def __call__(self, content, picked):
        response = self.client.post(self.url, data={"crop": picked or "Auto"}, files={"image": ("photo", content, "image/jpeg")})
        response.raise_for_status()
        outcome = PhotoOutcome.model_validate(response.json(), strict=True)
        if outcome.status == "passed" and outcome.identified_crop is None:
            raise ValueError("Photo check did not identify a crop")
        return outcome.model_dump()
