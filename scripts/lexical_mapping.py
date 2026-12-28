"""Extract raw token embeddings for isolated words from the six study models."""

import argparse
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NAMES = {
    "bge-base-en-v1.5": "bge-base",
    "modernbert-base": "modernbert",
    "gpt2": "gpt2",
    "pythia-160m": "pythia",
    "bart-base": "bart",
    "t5-base": "t5",
}


def extract_model(words, model_id, revision, output_name, output_root):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision, dtype="auto")
    model.eval()
    weights = model.get_input_embeddings().weight.detach()
    if weights.shape[1] != 768:
        raise ValueError(f"Unexpected embedding shape for {model_id}: {weights.shape}")

    for word in words:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"No tokens for {word!r} in {model_id}")
        tokens = tokenizer.convert_ids_to_tokens(ids)
        record = {
            "word": word,
            "model": model_id,
            "revision": revision,
            "dimensions": weights.shape[1],
            "token_count": len(ids),
            "tokens": [
                {
                    "position": position,
                    "token": token,
                    "token_id": token_id,
                    "embedding": weights[token_id].tolist(),
                }
                for position, (token, token_id) in enumerate(zip(tokens, ids, strict=True))
            ],
        }
        directory = output_root / word
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{output_name}.json"
        data = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
        path.write_text(data + "\n", encoding="utf-8")
    print(f"{model_id}: wrote {len(words)} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word_list", type=Path, help="Text file with one lowercase word per line")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory for per-word results")
    args = parser.parse_args()
    words = args.word_list.read_text(encoding="utf-8-sig").splitlines()
    if not words or any(not (w.isalpha() and w.islower()) for w in words):
        parser.error("Provide one lowercase word per line without spaces.")
    if len(set(words)) != len(words):
        parser.error("The word list contains duplicates.")

    inputs = tomllib.loads((ROOT / "inputs.toml").read_text(encoding="utf-8"))
    for alias, output_name in OUTPUT_NAMES.items():
        model_id = inputs["aliases"][alias]
        revision = inputs["models"][model_id]
        extract_model(words, model_id, revision, output_name, args.output_root)


if __name__ == "__main__":
    main()
