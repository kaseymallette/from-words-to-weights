# A Word Families

**Phase** 1 — Lexical Mapping

*Morphology*

**Status:** Ten bases selected, family records under review

[Study overview](../../README.md) · [Search script](../../scripts/search_bawf.py) · [Candidate records](candidates.json)

## Research Question

How often does each tokenizer preserve a base word’s token sequence in its inflected forms and derived words?

The [Ze study](../ze/README.md) examined shared letters across families. This study starts with a family and asks what survives when the word changes. For example, does the token sequence for *act* appear at the start of *acts*, *acted*, *acting*, and *action*?

## Selected Families

**Selection criteria:** Ten word families whose base words begin with `a` and can function as verbs.

Start with *answer*. Adding `-ed` gives *answered*. Adding `un-` puts the base in the middle of *unanswered*. Does the tokenizer still give *answer* the same sequence of token IDs in all three words?

The [ten bases](bases.txt) were chosen from [46 eligible candidates](candidates.json). The arrows show examples of how words in each family change. The counts include all [499 BAWF records](families.json), including rare spellings.

| Base | BAWF records | Word family examples |
|---|---:|---|
| absorb | 47 | absorb → absorbent → nonabsorbent<br>absorb → absorbable → unabsorbable |
| accept | 36 | accept → acceptable → acceptability<br>accept → acceptance → nonacceptance |
| act | 193 | act → actor → actors<br>act → active → activity |
| adopt | 37 | adopt → adoptable → unadoptable<br>adopt → adoption → readoption |
| align | 38 | align → realign → realignment<br>align → alignment → misalignment |
| answer | 27 | answer → answered → unanswered<br>answer → answerable → unanswerable |
| appear | 27 | appear → disappear → disappearance<br>appear → reappear → reappearance |
| appoint | 36 | appoint → reappoint → reappointment<br>appoint → disappoint → disappointment |
| arm | 42 | arm → armed → unarmed<br>arm → disarm → disarmament |
| ask | 16 | ask → asked → unasked<br>ask → askable → unaskable |

## Selection Method

The [British and American Word Families Project](https://cgg-projects.github.io/BAWF_V1/) supplies the word forms and family annotations. Its [full word-family file](https://github.com/cgg-projects/BAWF_V1/blob/ea16eab03561b897007d2555e9b2c1816beaa7fe/BAWF_FINAL.csv.gz) is pinned by revision and SHA-256 in [inputs.toml](../../inputs.toml). The annotations are AI-assisted and require review.

1. Select BAWF `Baseword` entries beginning with `a` that occur in WordNet 3.0’s verb index. Only the index is used. No definitions enter the experiment.
2. Require lowercase ASCII words with recorded Zipf frequencies. The base and its literal `-s`, `-ed`, and `-ing` forms must occur under the same `Baseword` and share its `FLemma`. This keeps the spelling of the base intact and excludes irregular forms and spelling changes.
3. Within that family, select the most frequent other word that starts with the base, is its own `FLemma`, has a recorded `Suffix_1`, and has a word Zipf frequency of at least 2. Break ties alphabetically.
4. Rank families by the lowest `Word_frq_Zipf` among the four verb forms, highest first. Break ties alphabetically by base. This favors families in which even the least frequent verb form is relatively common.

These rules screen candidate bases only. For each selected base, the script retrieves every row with that exact `Baseword` value. It retains the source word, lemma, first prefix and suffix, frequency, and morphological parse. There is no per-family limit or frequency cutoff at this stage.

## Reproduce the Search

From the repository root, prepare the pinned WordNet archive and reproduce the candidate search and retrieve the selected families. The first search downloads the compressed BAWF file into the project’s ignored `.venv/bawf/` cache. Subsequent searches verify and reuse it.

```sh
python -m uv run --locked scripts/prepare_wordnet.py
python -m uv run --locked scripts/search_bawf.py --prefix a --limit 46 --output experiments/a-word-families/candidates.json
python -m uv run --locked scripts/search_bawf.py --bases experiments/a-word-families/bases.txt --output experiments/a-word-families/families.json
```

To inspect an entire BAWF family without the ranking filters, search by exact baseword. The columns show the word, lemma, and word Zipf frequency.

```sh
python -m uv run --locked scripts/search_bawf.py --base ask
```

## Planned Measurements

After reviewing the source records, tokenize each base and relative independently. Check whether the complete base token sequence occurs anywhere in the relative, recording its position so prefixed forms can be studied separately. For example, does *disappearance* preserve the tokens in *appear*? Report inflections and derivations separately. Within each model, verify that repeated token IDs retrieve the same raw embedding vectors.
