# Synonyms

**Phase** 1 — Lexical Mapping

*Lexical Semantics*

**Status:** Synonym links under review

[Study overview](../../README.md)

## Research Question

Within each model, how does embedding similarity to *emotion* change from direct synonyms to synonyms of those synonyms?

Among direct synonyms, are words classified as *strongest* closer to *emotion* than those classified as *strong*?

## Word Selection

The experiment starts with the noun *emotion* in the sense of *mental state*. Both steps use only the *strongest* and *strong* synonym groups on [Thesaurus.com](https://www.thesaurus.com/browse/emotion).

| Selection | Count |
|---|---:|
| Reference word (*emotion*) | 1 |
| Direct synonyms (23 strongest, 23 strong) | 46 |
| Additional distinct words | 1,235 |
| **Total distinct words** | **1,282** |

### Strongest Synonyms (23)

`affection, anger, concern, desire, despair, empathy, excitement, feeling, fervor, grief, happiness, joy, love, passion, pride, rage, remorse, sadness, sentiment, shame, sorrow, sympathy, warmth`

### Strong Synonyms (23)

`affect, agitation, ardor, commotion, despondency, disturbance, drive, ecstasy, elation, excitability, inspiration, melancholy, perturbation, responsiveness, satisfaction, sensation, sensibility, sensitiveness, thrill, tremor, vehemence, vibes, zeal`

## Synonyms of Synonyms

Looking up each direct synonym produced **2,147 distinct source–target pairs**. Three paths lead to *zest*.

```text
emotion → zeal    → zest
emotion → ardor   → zest
emotion → passion → zest
```

The index preserves all three paths and counts *zest* once. The same rule applies when a path returns to *emotion* or another direct synonym.

## Experimental Data

| File | Contents |
|---|---|
| [links.tsv](links.tsv) | Source and target words, sense numbers, parts of speech, and synonym strengths |
| [synonyms_counts.csv](synonyms_counts.csv) | Counts by strength, overlap between groups, and distinct words for each source word |
| [synonyms.json](synonyms.json) | Synonym lists by word, paths to each second-step word, and entries flagged for review |

In the CSV, `both` counts words that appear in both strength groups across senses. The `distinct` column counts each word once. For *concern*, the two groups share one word, giving 15 + 23 − 1 = 37 distinct words.

## Methodological Considerations

Both steps exclude multiword expressions and retain hyphenated words. The second step includes all listed senses and parts of speech within the two selected groups. A two-step link does not establish synonymy with *emotion*. For example, [*drive*](https://www.thesaurus.com/browse/drive) can refer to motivation or travel.

The index flags **21 entries** with multiple senses or non-noun readings for review before model extraction. No embedding comparisons have been run.

## Reproducing the Index

The saved snapshot in `links.tsv` records links from `https://www.thesaurus.com/browse/<source>`. Sense numbers follow the order of synonym sections on each page. Each link retains its own strength label.

Run the [index builder](../../scripts/build_synonyms.py) from the repository root to verify the two first-step groups and rebuild both the JSON lists and CSV counts offline.

```sh
python -m uv run --locked scripts/build_synonyms.py
```
