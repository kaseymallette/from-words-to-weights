"""Load a pinned tokenizer and model for evaluation."""

import argparse
import tomllib
from pathlib import Path

from transformers import AutoModel, AutoTokenizer


def main():
    inputs_path = Path(__file__).resolve().parents[1] / "inputs.toml"
    inputs = tomllib.loads(inputs_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=inputs["aliases"], help="Checkpoint to load",
    )
    args = parser.parse_args()
    model_id = inputs["aliases"][args.model]
    revision = inputs["models"][model_id]

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision)
    model.eval()
    print(f"Loaded {model_id} at {revision} with {len(tokenizer)} tokens.")


if __name__ == "__main__":
    main()
