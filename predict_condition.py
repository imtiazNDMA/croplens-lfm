"""Run the saved closed-set crop/condition adapter on one image."""

import argparse
from pathlib import Path

from condition_inference import ConditionPredictor
from finetune_crops import load_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    result = ConditionPredictor(args.adapter).predict(load_image(args.image))
    if result["label"] == "INVALID":
        raise ValueError(f"Invalid or unsupported model answer: {result['raw']!r}")
    print(result["raw"])


if __name__ == "__main__":
    main()
