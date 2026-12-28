"""Compare two models' saved token sequences, IDs, and raw input embeddings."""

import argparse
import json
from decimal import Decimal
from itertools import combinations
from pathlib import Path


def load_model_results(directories, name):
    sequences = {}
    vocabulary = {}
    checkpoints = set()
    for directory in directories:
        path = directory / f"{name}.json"
        record = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        checkpoints.add((record["model"], record["revision"]))
        tokens = record["tokens"]
        if record["word"] != directory.name or not tokens or len(tokens) != record["token_count"]:
            raise ValueError(f"Invalid word or token count in {path}")
        sequences[directory.name] = [item["token"] for item in tokens]
        for position, item in enumerate(tokens):
            token = item["token"]
            vector = item["embedding"]
            if item["position"] != position or len(vector) != record["dimensions"] or not vector:
                raise ValueError(f"Invalid position or embedding length in {path}")
            entry = (item["token_id"], vector)
            if vocabulary.setdefault(token, entry) != entry:
                raise ValueError(f"Inconsistent ID or embedding for {token!r} in {path}")
    if len(checkpoints) != 1:
        raise ValueError(f"Expected one checkpoint for {name}, found {len(checkpoints)}")
    model, revision = checkpoints.pop()
    return sequences, vocabulary, {"name": name, "model": model, "revision": revision}


def compare(first, second):
    words_a, vocab_a, left = first
    words_b, vocab_b, right = second
    words = {
        word: {"left": tokens, "right": words_b[word], "identical": tokens == words_b[word]}
        for word, tokens in words_a.items()
    }

    # Match by exact token text before comparing IDs, which are local to each model.
    shared = {}
    for token in sorted(vocab_a.keys() & vocab_b.keys()):
        id_a, a = vocab_a[token]
        id_b, b = vocab_b[token]
        if len(a) != len(b):
            raise ValueError(f"Embedding dimensions differ for {token!r}")
        equal = sum(x == y for x, y in zip(a, b, strict=True))
        shared[token] = {
            "left_id": id_a, "right_id": id_b,
            "equal_coordinates": equal, "dimensions": len(a),
        }

    summary = {
        "words": len(words),
        "identical_sequences": sum(w["identical"] for w in words.values()),
        "shared_tokens": len(shared),
        "matching_ids": sum(t["left_id"] == t["right_id"] for t in shared.values()),
        "identical_vectors": sum(t["equal_coordinates"] == t["dimensions"] for t in shared.values()),
        "equal_coordinates": sum(t["equal_coordinates"] for t in shared.values()),
        "total_coordinates": sum(t["dimensions"] for t in shared.values()),
    }
    return {"left": left, "right": right, "summary": summary, "words": words, "shared_tokens": shared}


def show(report):
    left, right = report["left"]["name"], report["right"]["name"]
    s = report["summary"]
    if s["identical_sequences"] < s["words"]:
        print(f"Different token sequences\nWord\t{left}\t{right}")
        for word, row in report["words"].items():
            if not row["identical"]:
                print(f"{word}\t{row['left']!a}\t{row['right']!a}")
        print()
    print(f"Token\t{left} ID\t{right} ID\tEqual coordinates")
    for token, t in report["shared_tokens"].items():
        print(f"{token!a}\t{t['left_id']}\t{t['right_id']}\t{t['equal_coordinates']}/{t['dimensions']}")

    print(f"Identical token sequences: {s['identical_sequences']}/{s['words']} words")
    print(f"Shared distinct tokens: {s['shared_tokens']}")
    if s["shared_tokens"]:
        print(f"Matching token IDs: {s['matching_ids']}/{s['shared_tokens']}")
        print(f"Identical embedding vectors: {s['identical_vectors']}/{s['shared_tokens']}")
        print(f"Equal coordinates: {s['equal_coordinates']:,}/{s['total_coordinates']:,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing one folder per word")
    parser.add_argument("left", nargs="?", help="First model filename without .json")
    parser.add_argument("right", nargs="?", help="Second model filename without .json")
    parser.add_argument("--all-pairs", action="store_true",
                        help="Write each unique pair to the sibling comparisons directory")
    args = parser.parse_args()
    if args.all_pairs and args.left:
        parser.error("Omit model names with --all-pairs")
    if not args.all_pairs and not args.right:
        parser.error("Supply two model names or --all-pairs")
    try:
        directories = sorted(p for p in args.results.iterdir() if p.is_dir() and any(p.glob("*.json")))
        if not directories:
            raise ValueError(f"No word results found in {args.results}")
        if not args.all_pairs:
            show(compare(load_model_results(directories, args.left),
                         load_model_results(directories, args.right)))
            return

        names = sorted({p.stem for d in directories for p in d.glob("*.json")})
        if len(names) < 2:
            raise ValueError("At least two models are required")
        models = {name: load_model_results(directories, name) for name in names}
        output = args.results.parent / "comparisons"
        output.mkdir(exist_ok=True)
        for left, right in combinations(names, 2):
            report = compare(models[left], models[right])
            path = output / f"{left}-{right}.json"
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(path)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
