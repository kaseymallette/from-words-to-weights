"""Count words and morphological families containing the exact token 'ze'."""

import json
import tomllib

from lexical_mapping import OUTPUT_NAMES, ROOT

EXPERIMENT = ROOT / "experiments/ze"

FAMILIES = {
    "zeal": ("zeal", "zealous"),
    "zest": ("zest", "zesty"),
    "zero": ("zero", "zeros", "zeroed"),
    "zebra": ("zebra",),
    "zenith": ("zenith",),
    "zephyr": ("zephyr",),
}


def matching_words(words, name, model, revision):
    matches = []
    shared_id = None
    for word in words:
        path = EXPERIMENT / "results" / word / f"{name}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["word"], record["model"], record["revision"]) != (word, model, revision):
            raise ValueError(f"Unexpected word or checkpoint in {path}")
        tokens = record["tokens"]
        if not tokens or len(tokens) != record["token_count"]:
            raise ValueError(f"Incomplete token list in {path}")
        ids = {t["token_id"] for t in tokens if t["token"] == "ze"}
        if not ids:
            continue
        if shared_id is None:
            shared_id = next(iter(ids))
        if ids != {shared_id}:
            raise ValueError(f"Inconsistent 'ze' token ID in {path}")
        matches.append(word)
    return shared_id, matches


def main():
    words = (EXPERIMENT / "ze.txt").read_text(encoding="utf-8-sig").splitlines()
    grouped_words = [word for members in FAMILIES.values() for word in members]
    if sorted(words) != sorted(grouped_words) or len(words) != len(set(words)):
        raise ValueError("Each word in ze.txt must occur exactly once in the six families.")
    inputs = tomllib.loads((ROOT / "inputs.toml").read_text(encoding="utf-8"))
    for alias, name in OUTPUT_NAMES.items():
        model = inputs["aliases"][alias]
        token_id, matches = matching_words(words, name, model, inputs["models"][model])
        label = "-" if token_id is None else str(token_id)
        families = [key for key, members in FAMILIES.items() if set(matches).intersection(members)]
        print(f"{name} (ID {label})")
        print(f"  Words {len(matches)}/{len(words)}: {', '.join(matches) or 'none'}")
        print(f"  Families {len(families)}/{len(FAMILIES)}: {', '.join(families) or 'none'}")


if __name__ == "__main__":
    main()
