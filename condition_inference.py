"""Shared saved-adapter inference for the CLI, release evaluation, and local demo."""

import hashlib
import json
from pathlib import Path

from unsloth import FastVisionModel
import torch

from finetune_conditions import make_question, parse_answer


def adapter_fingerprint(adapter):
    adapter = Path(adapter)
    required = {"adapter_model.safetensors", "adapter_config.json", "condition-pilot.json", "processor_config.json",
                "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    if not required <= {path.name for path in adapter.iterdir() if path.is_file()}:
        raise ValueError("Adapter/processor artifacts are incomplete")
    fingerprints = {}
    for path in sorted(adapter.iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                fingerprints[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprints


class ConditionPredictor:
    def __init__(self, adapter, expected_fingerprint=None):
        adapter = Path(adapter)
        self.fingerprint = adapter_fingerprint(adapter)
        if expected_fingerprint is not None and self.fingerprint != expected_fingerprint:
            raise ValueError("Adapter differs from the frozen release")
        self.config = json.loads((adapter / "condition-pilot.json").read_text(encoding="utf-8"))
        self.labels = self.config["classes"]
        self.version = self.fingerprint["adapter_model.safetensors"][:12]
        self.model, self.processor = FastVisionModel.from_pretrained(
            str(adapter), max_seq_length=2048, dtype=torch.bfloat16, load_in_4bit=False)
        FastVisionModel.for_inference(self.model)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": make_question(self.labels)}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)

    def predict(self, image):
        inputs = self.processor(image, self.prompt, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=48)
        raw = self.processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        label = parse_answer(raw, self.labels)
        return {"label": label, "answer": json.loads(raw) if label != "INVALID" else None, "raw": raw}
