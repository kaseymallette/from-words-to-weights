# Experiment 1 — Ze

**Phase:** 1 — Lexical Mapping

[Back to the study overview](../../README.md)

## Research Question

Within each model, do words from different morphological families share the same token `ze`?

## Word Selection and Morphological Families

**Selection criteria:** 10 words, 4–7 letters, beginning with `ze`.

**Word list:** `zeal, zealous, zebra, zenith, zephyr, zero, zeroed, zeros, zest, zesty`

The ten words form six groups for this analysis. Each group counts once if at least one member contains the exact token `ze`. For example, *zeal* and *zealous* count as two words but one family.

| Family | Words in the experiment |
|---|---|
| zeal | zeal, zealous |
| zest | zest, zesty |
| zero | zero, zeros, zeroed |
| zebra | zebra |
| zenith | zenith |
| zephyr | zephyr |

## Methodology

Each of the six [study models](../../README.md#models) uses its own tokenizer and the checkpoint revision pinned in [inputs.toml](../../inputs.toml). The [extraction script](../../scripts/lexical_mapping.py) processes each lowercase word in isolation, without leading spaces or added special tokens. It preserves native token markers and retrieves the 768 values in each token's row of the input embedding matrix. No model forward pass, prompt, or definition is involved.

The analysis counts only the exact token `ze`. A longer token such as `zen` does not count. A model meets the criterion when the same `ze` token ID occurs in at least two of the six families.

## Running the Experiment

From the repository root, run the following command with the locked environment. WordNet is unnecessary for this phase.

```sh
python -m uv run --locked scripts/lexical_mapping.py experiments/ze/ze.txt --output-root experiments/ze/results
```

The script requires a [word list](ze.txt) with one lowercase word per line and an output directory. It loads one pinned model at a time and writes a JSON file for each word and model. Rerunning the command replaces matching files in [experiments/ze/results/](results/).

Run [check_ze.py](../../scripts/check_ze.py) to count matching words and families in the saved results. The script checks that the token ID matches across words within each model. It does not reload the models.

```sh
python -m uv run --locked scripts/check_ze.py
```

## Results

### Shared Tokens Across Morphological Families

**Four of the six models** shared `ze` across morphological families. All four used it in the *zeal* and *zephyr* groups. BGE-base used it in a third group, *zest*, while T5 used it in *zebra*. No model used it in the *zero* or *zenith* groups.

| Architecture | Model | Families | Words | Token ID | Matching words |
|---|---|---:|---:|---:|---|
| Encoder | BGE-base | 3/6 | 5/10 | 27838 | zeal, zealous, zephyr, zest, zesty |
| Encoder | ModernBERT | 2/6 | 3/10 | 2721 | zeal, zealous, zephyr |
| Decoder | GPT-2 | 0/6 | 0/10 | — | None |
| Decoder | Pythia | 2/6 | 3/10 | 2721 | zeal, zealous, zephyr |
| Encoder-decoder | BART | 0/6 | 0/10 | — | None |
| Encoder-decoder | T5 | 3/6 | 4/10 | 776 | zeal, zealous, zebra, zephyr |

### Zeal, Zealous, and Zephyr

The table shows one model from each architecture that tokenized `ze` separately in [*zeal*](results/zeal/), [*zealous*](results/zealous/), and [*zephyr*](results/zephyr/).

| Architecture | Model | zeal | zealous | zephyr |
|---|---|---|---|---|
| Encoder | ModernBERT | **`ze`** `al` | **`ze`** `alous` | **`ze`** `ph` `yr` |
| Decoder | Pythia | **`ze`** `al` | **`ze`** `alous` | **`ze`** `ph` `yr` |
| Encoder-decoder | T5 | `▁` **`ze`** `al` | `▁` **`ze`** `al` `ous` | `▁` **`ze`** `phy` `r` |

Within each model, all three words shared the same `ze` token ID. All 768 values in its raw input embedding matched exactly across the three words.

These three words were the **only words GPT-2 and Pythia tokenized differently**. Both models are decoders. GPT-2 split off the initial `z`, while Pythia kept `ze` together.

| Word | GPT-2 | Pythia |
|---|---|---|
| zeal | **`z`** `eal` | **`ze`** `al` |
| zealous | **`z`** `ealous` | **`ze`** `alous` |
| zephyr | **`z`** `eph` `yr` | **`ze`** `ph` `yr` |

The two decoders produced identical token sequences for the other seven words.

### Cross-Model Comparisons

| Comparison | Tokenization | Token IDs | Embeddings |
|---|---|---|---|
| ModernBERT vs. Pythia | 10/10 | 15/15 | 0/15 |
| GPT-2 vs. BART | 10/10 | 0/14 | 0/14 |
| GPT-2 vs. Pythia | 7/10 | 0/11 | 0/11 |

*Each fraction shows exact matches out of the total compared. Tokenization counts words. Token IDs and embeddings count distinct tokens shared by each model pair.*

#### ModernBERT vs. Pythia

ModernBERT and Pythia split all ten words into the same token sequences. Both assigned `ze` the ID `2721`. Within each model, *zeal*, *zealous*, and *zephyr* shared one embedding for `ze`. Across the two models, all 768 values for that token differed.

| Word | ModernBERT | Pythia | Shared token IDs |
|---|---|---|---|
| zeal | `ze` `al` | `ze` `al` | 2721, 267 |
| zealous | `ze` `alous` | `ze` `alous` | 2721, 19357 |
| zebra | `z` `ebra` | `z` `ebra` | 91, 25656 |
| zenith | `zen` `ith` | `zen` `ith` | 5282, 334 |
| zephyr | `ze` `ph` `yr` | `ze` `ph` `yr` | 2721, 545, 6147 |
| zero | `zero` | `zero` | 10528 |
| zeroed | `zero` `ed` | `zero` `ed` | 10528, 264 |
| zeros | `zer` `os` | `zer` `os` | 8260, 375 |
| zest | `z` `est` | `z` `est` | 91, 383 |
| zesty | `z` `esty` | `z` `esty` | 91, 14197 |

All 15 distinct tokens had matching IDs. None of the 15 embedding vectors matched exactly, and none of the 11,520 corresponding coordinates were equal.

To reproduce the [saved comparison](comparisons/modernbert-pythia.json), run this command from the repository root.

```sh
python -m uv run --locked scripts/compare_models.py experiments/ze/results modernbert pythia
```

#### GPT-2 vs. BART

GPT-2 and BART split all ten words into the same token sequences. In both models, *zeal*, *zealous*, and *zephyr* began with `z`. GPT-2 assigned it the ID `89` and BART assigned it `329`. Across the two models, all 768 values for that token differed.

| Word | GPT-2 | BART | GPT-2 token IDs | BART token IDs |
|---|---|---|---|---|
| zeal | `z` `eal` | `z` `eal` | 89, 2287 | 329, 18696 |
| zealous | `z` `ealous` | `z` `ealous` | 89, 15746 | 329, 30783 |
| zebra | `z` `ebra` | `z` `ebra` | 89, 37052 | 329, 31898 |
| zenith | `zen` `ith` | `zen` `ith` | 4801, 342 | 7889, 3432 |
| zephyr | `z` `eph` `yr` | `z` `eph` `yr` | 89, 27446, 2417 | 329, 35699, 4503 |
| zero | `zero` | `zero` | 22570 | 18556 |
| zeroed | `zero` `ed` | `zero` `ed` | 22570, 276 | 18556, 196 |
| zeros | `zer` `os` | `zer` `os` | 9107, 418 | 6403, 366 |
| zest | `z` `est` | `z` `est` | 89, 395 | 329, 990 |
| zesty | `z` `esty` | `z` `esty` | 89, 9673 | 329, 27668 |

All 14 distinct tokens had different IDs. None of the 14 embedding vectors matched exactly, and none of the 10,752 corresponding coordinates were equal.

To reproduce the [saved comparison](comparisons/bart-gpt2.json), run this command from the repository root.

```sh
python -m uv run --locked scripts/compare_models.py experiments/ze/results gpt2 bart
```

#### GPT-2 vs. Pythia

The full table shows token sequences and IDs for all ten words. Bold marks the three words whose token sequences differed.

| Word | GPT-2 | Pythia | GPT-2 token IDs | Pythia token IDs |
|---|---|---|---|---|
| **zeal** | `z` `eal` | `ze` `al` | 89, 2287 | 2721, 267 |
| **zealous** | `z` `ealous` | `ze` `alous` | 89, 15746 | 2721, 19357 |
| zebra | `z` `ebra` | `z` `ebra` | 89, 37052 | 91, 25656 |
| zenith | `zen` `ith` | `zen` `ith` | 4801, 342 | 5282, 334 |
| **zephyr** | `z` `eph` `yr` | `ze` `ph` `yr` | 89, 27446, 2417 | 2721, 545, 6147 |
| zero | `zero` | `zero` | 22570 | 10528 |
| zeroed | `zero` `ed` | `zero` `ed` | 22570, 276 | 10528, 264 |
| zeros | `zer` `os` | `zer` `os` | 9107, 418 | 8260, 375 |
| zest | `z` `est` | `z` `est` | 89, 395 | 91, 383 |
| zesty | `z` `esty` | `z` `esty` | 89, 9673 | 91, 14197 |

The models shared 11 distinct tokens. Each had a different ID in the two models. None of the 11 embedding vectors matched exactly, and none of the 8,448 corresponding coordinates were equal.

To reproduce the [saved comparison](comparisons/gpt2-pythia.json), run this command from the repository root.

```sh
python -m uv run --locked scripts/compare_models.py experiments/ze/results gpt2 pythia
```

## Raw Experimental Data

[View the raw experimental data](results/) (`experiments/ze/results/`)

Each of the ten word directories contains six JSON files, one per model. Each file records the checkpoint, revision, ordered tokens, token IDs, and raw input embeddings.

## Pairwise Comparisons

The [comparison script](../../scripts/compare_models.py) matches tokens by their exact text and counts each distinct token once. It compares saved values at the same coordinate without rounding or tolerance. These counts measure numerical equality only. They do not establish whether the models represent similar meanings.

To regenerate [all 15 pairwise comparisons](comparisons/) from the saved results, run the following command. Each JSON file records both checkpoint revisions, the token sequences for each word, and the IDs and exact coordinate match counts for each shared token.

```sh
python -m uv run --locked scripts/compare_models.py experiments/ze/results --all-pairs
```
