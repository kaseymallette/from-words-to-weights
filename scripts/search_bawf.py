"""Search pinned BAWF baseword families or rank balanced candidate sets."""

import argparse
import csv
import gzip
import hashlib
import json
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("Baseword", "Word", "FLemma", "Prefix_1", "Suffix_1", "Word_frq_Zipf", "GPT_Coded_Word_Parts")


def get_archive(source):
    archive = ROOT / ".venv" / "bawf" / source["sha256"] / "BAWF_FINAL.csv.gz"
    if archive.exists():
        data = archive.read_bytes()
    else:
        with urlopen(source["url"], timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"BAWF checksum mismatch. Check the source and cache at {archive}")
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(data)
    return archive


def search(archive, prefix, bases):
    # Some records contain invalid UTF-8. Retain those bytes as escapes in JSON.
    with gzip.open(archive, "rt", encoding="utf-8-sig", errors="backslashreplace", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        indices = [header.index(field) for field in FIELDS]
        for row in rows:
            family = row[indices[0]]
            if family in bases or (prefix and family.startswith(prefix)):
                yield {key: row[i] for key, i in zip(FIELDS, indices)}


def frequency(row):
    return float(row["Word_frq_Zipf"])


def verb_index(source):
    archive = ROOT / ".venv/nltk_data/corpora/wordnet.zip"
    if not archive.exists():
        raise ValueError("Run scripts/prepare_wordnet.py before ranking verbs")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
            raise ValueError("WordNet checksum mismatch")
    with zipfile.ZipFile(archive) as corpus:
        lines = corpus.read("wordnet/index.verb").decode("ascii").splitlines()
    return {line.split()[0] for line in lines if line and not line.startswith(" ")}


def rank(rows, verbs):
    families = defaultdict(dict)
    for row in rows:
        word, base = row["Word"], row["Baseword"]
        if base not in verbs or not row["Word_frq_Zipf"]:
            continue
        if not (word.isascii() and word.isalpha() and word.islower() and word.startswith(base)):
            continue
        if word in families[base]:
            raise ValueError(f"Duplicate BAWF record for {base} / {word}")
        families[base][word] = row

    candidates = []
    for base, members in families.items():
        # Query the four spellings in BAWF. Never supply a missing form.
        forms = [base + ending for ending in ("", "s", "ed", "ing")]
        if not all(w in members and members[w]["FLemma"] == base for w in forms):
            continue
        relatives = [
            r for w, r in members.items()
            if w != base and r["FLemma"] == w and r["Suffix_1"] and frequency(r) >= 2
        ]
        if not relatives:
            continue
        selected = [members[w] for w in forms]
        candidates.append({
            "base": base,
            "minimum_verb_zipf": min(map(frequency, selected)),
            "verb_forms": selected,
            "suffixed_lemma": min(relatives, key=lambda r: (-frequency(r), r["Word"])),
        })
    return sorted(candidates, key=lambda c: (-c["minimum_verb_zipf"], c["base"]))


def collect_families(rows, bases):
    groups = {base: [] for base in bases}
    for row in rows:
        groups[row["Baseword"]].append(row)
    for base, records in groups.items():
        if not records:
            raise ValueError(f"No BAWF records for {base}")
        records.sort(key=lambda r: r["Word"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prefix", type=str.lower, help="Rank regular verb families starting with this text")
    mode.add_argument("--base", type=str.lower, help="List every record for one exact Baseword")
    mode.add_argument("--bases", type=Path, help="Retrieve full families from a list of basewords")
    parser.add_argument("--limit", type=int, help="Number of ranked families (default 10)")
    parser.add_argument("--output", type=Path, help="Save selected BAWF fields and provenance as JSON")
    args = parser.parse_args()
    if not (args.prefix or args.base or args.bases):
        parser.error("Provide a nonempty search term")
    if args.limit is not None and (not args.prefix or args.limit < 1):
        parser.error("--limit requires --prefix and a positive number")

    inputs = tomllib.loads((ROOT / "inputs.toml").read_text(encoding="utf-8"))
    source = inputs["bawf"]
    bases = [args.base] if args.base else []
    if args.bases:
        bases = args.bases.read_text(encoding="utf-8-sig").splitlines()
        if not bases or len(set(bases)) != len(bases) or not all(bases):
            parser.error("Expected one distinct baseword per line")
    rows = search(get_archive(source), args.prefix, set(bases))
    report = {"source": source}
    if args.bases:
        report["families"] = collect_families(rows, bases)
        for base, records in report["families"].items():
            print(f"{base}: {len(records)} records")
    elif args.base:
        records = sorted(rows, key=lambda r: r["Word"])
        report.update(base=args.base, records=records)
        print(f"{args.base}: {len(records)} records")
        for row in records:
            print(row["Word"], row["FLemma"], row["Word_frq_Zipf"], sep="\t")
    else:
        report["wordnet"] = inputs["wordnet"]
        candidates = rank(rows, verb_index(inputs["wordnet"]))
        limit = args.limit or 10
        report.update(prefix=args.prefix, limit=limit, eligible=len(candidates),
                      families=candidates[:limit])
        print(f"{len(candidates)} eligible families")
        print("Verb forms | Suffixed lemma | Minimum verb Zipf")
        for family in report["families"]:
            words = ", ".join(r["Word"] for r in family["verb_forms"])
            print(words, family["suffixed_lemma"]["Word"], family["minimum_verb_zipf"], sep=" | ")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
