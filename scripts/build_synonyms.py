"""Build a two-step synonym index from Experiment 3's saved Thesaurus.com links."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/emotions"


def summarize(entries):
    strongest = {term for _, _, strength, term in entries if strength == "strongest"}
    strong = {term for _, _, strength, term in entries if strength == "strong"}
    return {
        "distinct_count": len(strongest | strong),
        "strongest": sorted(strongest),
        "strong": sorted(strong),
        "both": sorted(strongest & strong),
    }


def build(rows):
    links = defaultdict(set)
    for source, sense, pos, strength, term in rows:
        if not term or int(sense) < 1 or strength not in {"strongest", "strong", "weak"}:
            raise ValueError(f"Invalid synonym record for {source}: {term}")
        if strength != "weak" and not any(c.isspace() for c in source + term):
            links[source].add((int(sense), pos, strength, term))

    initial = links.pop("emotion", set())
    seeds = {term: strength for _, _, strength, term in initial}
    if len(initial) != 46 or Counter(seeds.values()) != {"strongest": 23, "strong": 23}:
        raise ValueError("Expected 23 strongest and 23 strong direct synonyms")
    if set(links) != set(seeds):
        raise ValueError(f"Unexpected or missing source pages: {sorted(set(links) ^ set(seeds))}")

    via = defaultdict(set)
    review = {}
    for seed, entries in links.items():
        senses = {(number, pos) for number, pos, _, _ in entries}
        if len(senses) > 1 or any(pos != "noun" for _, pos in senses):
            review[seed] = dict(sorted(senses))
        for _, _, _, term in entries:
            via[term].add(seed)

    new_terms = set(via) - set(seeds) - {"emotion"}
    by_word = {"emotion": summarize(initial)}
    for word in by_word["emotion"]["strongest"] + by_word["emotion"]["strong"]:
        by_word[word] = summarize(links[word])
    return {
        "reference": "emotion",
        "by_word": by_word,
        "direct": dict(sorted(seeds.items())),
        "second_step_via": {term: sorted(via[term]) for term in sorted(via)},
        "review_senses": dict(sorted(review.items())),
        "counts": {
            "direct": len(seeds),
            "second_step_paths": sum(map(len, via.values())),
            "second_step_terms": len(via),
            "new_terms": len(new_terms),
            "total_including_reference": 1 + len(seeds) + len(new_terms),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links", type=Path, default=EXPERIMENT / "links.tsv")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "synonyms.json")
    args = parser.parse_args()
    with args.links.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, []) != ["source", "sense", "part_of_speech", "strength", "target"]:
            parser.error("Unexpected links.tsv header")
        report = build(rows)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts_path = args.output.with_name(args.output.stem + "_counts.csv")
    with counts_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["word", "relation_to_emotion", "strongest", "strong", "both", "distinct"])
        for word, entry in report["by_word"].items():
            writer.writerow([
                word, report["direct"].get(word, "reference"),
                len(entry["strongest"]), len(entry["strong"]), len(entry["both"]),
                entry["distinct_count"],
            ])
    print(json.dumps(report["counts"], indent=2))


if __name__ == "__main__":
    main()
