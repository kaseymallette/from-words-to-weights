# From Words to Weights

A computational linguistics study of lexical meaning across encoder, decoder, and encoder-decoder architectures, examining how embeddings, activations, and attention relate words to their WordNet definitions.

All experiments use pretrained models with fixed weights, without fine-tuning or parameter updates.

## Research Question

How is the relationship between a word and its meaning represented computationally, and how does that relationship vary across Transformer architectures?

## Models

The study compares six pretrained, open-weight models, two from each architectural family. All six use 768-dimensional hidden states.

| Architecture | Model | Parameters | Vocabulary | Dimensions |
|---|---|---:|---:|---:|
| Encoder | [BGE-base](https://huggingface.co/BAAI/bge-base-en-v1.5) | 109M | 30,522 | 768 |
| Encoder | [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) | 150M | 50,368 | 768 |
| Decoder | [GPT-2](https://huggingface.co/openai-community/gpt2) | 124M | 50,257 | 768 |
| Decoder | [Pythia](https://huggingface.co/EleutherAI/pythia-160m) | 160M | 50,304 | 768 |
| Encoder-decoder | [BART](https://huggingface.co/facebook/bart-base) | 139M | 50,265 | 768 |
| Encoder-decoder | [T5](https://huggingface.co/google-t5/t5-base) | 223M | 32,128 | 768 |

## Phase 1 — Lexical Mapping

Lexical mapping follows a word from its spelling to the numbers each model uses to represent it. This first phase examines words in isolation, before introducing WordNet definitions or sentence context.

For each of the six models, the analysis covers four steps.

1. **Tokenization** — Record how the tokenizer splits each word into one or more tokens.
2. **Token IDs** — Look up each token’s number in the model’s vocabulary.
3. **Embedding vectors** — Use each ID to retrieve a row of 768 learned values from the input embedding matrix.
4. **Shared tokens** — Identify words that share a token ID within the same model.

Each input is a single lowercase word with no leading space or added special tokens. This phase uses no prompts or text generation.

### Morphological Reference

The [British and American Word Families Project (BAWF)](https://cgg-projects.github.io/BAWF_V1/) provides the word forms, family groupings, and morphological annotations used in [Experiment 2](experiments/a-word-families/README.md). Its frequency data helped identify candidate word families.

Clarence Green, Elfrieda H. Hiebert, and Averil Coxhead describe the database in their [2026 study in *Frontiers in Psychology*](https://doi.org/10.3389/fpsyg.2026.1985734). The dataset revision and checksum are recorded in [inputs.toml](inputs.toml).

## Phase 2 — Lexical Reference

[Princeton WordNet 3.0](https://wordnet.princeton.edu/), accessed through [NLTK](https://www.nltk.org/howto/wordnet.html), provides a shared vocabulary of definitions, word senses, and semantic relationships.

- 155,287 unique lexical strings
- 117,659 synsets
- 206,941 word-sense pairs

### Experimental Design

- **Encoder (A and A′)** — Encode the word and its definition separately, then compare their representations across layers.
- **Decoder (A → B)** — Use teacher forcing to examine how the model predicts each successive token in the supplied definition.
- **Encoder-decoder (A and A′, A → B)** — Compare representations and trace how the decoder attends to the encoded word as it predicts each definition token.

## Experiments

| Experiment | Linguistic focus | Distinct vocabulary | Selection criteria | Reference |
|---|---|---:|---|---|
| 1 — [Ze](experiments/ze/README.md) | Orthography | 10 words | 10 words beginning with `ze`, 4–7 letters long | [Selected words](experiments/ze/ze.txt) |
| 2 — [A Word Families](experiments/a-word-families/README.md) | Morphology | 499 words | 10 word families whose base verbs begin with `a` | [BAWF](https://cgg-projects.github.io/BAWF_V1/) |
| 3 — [Synonyms](experiments/synonyms/README.md) | Lexical semantics | 1,282 words | 46 direct synonyms of *emotion* and their synonyms, limited to *strongest* and *strong* at both steps | [Thesaurus.com](https://www.thesaurus.com/browse/emotion) |

### Experiment 1 — [Ze](experiments/ze/README.md)

**Phase:** 1 — Lexical Mapping

**Selection criteria:** 10 words, 4–7 letters, beginning with `ze`.

**Word list:** `zeal, zealous, zebra, zenith, zephyr, zero, zeroed, zeros, zest, zesty`

**Research question**

Within each model, do words from different morphological families share the same token `ze`?

#### Scripts Used

| Script | Purpose |
|---|---|
| [lexical_mapping.py](scripts/lexical_mapping.py) | Extract tokens, token IDs, and raw input embeddings. |
| [check_ze.py](scripts/check_ze.py) | Identify shared `ze` tokens across words and morphological families. |
| [compare_models.py](scripts/compare_models.py) | Compare tokenization, vocabulary indexing, and embeddings across models. |

#### Results

**Four of the six models** shared `ze` across morphological families. All four used it in the *zeal* and *zephyr* groups. BGE-base used it in a third group, *zest*, while T5 used it in *zebra*. No model used it in the *zero* or *zenith* groups.

| Architecture | Model | Families | Words | Token ID | Matching words |
|---|---|---:|---:|---:|---|
| Encoder | BGE-base | 3/6 | 5/10 | 27838 | zeal, zealous, zephyr, zest, zesty |
| Encoder | ModernBERT | 2/6 | 3/10 | 2721 | zeal, zealous, zephyr |
| Decoder | GPT-2 | 0/6 | 0/10 | — | None |
| Decoder | Pythia | 2/6 | 3/10 | 2721 | zeal, zealous, zephyr |
| Encoder-decoder | BART | 0/6 | 0/10 | — | None |
| Encoder-decoder | T5 | 3/6 | 4/10 | 776 | zeal, zealous, zebra, zephyr |

#### Cross-Model Comparisons

**The same token can have the same ID in two models and still have different embeddings.** ModernBERT and Pythia both assigned `ze` the ID `2721`, yet all 768 embedding values differed. GPT-2 matched BART’s tokenization for all 10 words but assigned different IDs to all 14 shared tokens. GPT-2 matched Pythia’s tokenization for seven words. For *zeal*, *zealous*, and *zephyr*, GPT-2 split off the initial `z`, while Pythia kept `ze` together.

| Comparison | Tokenization | Token IDs | Embeddings |
|---|---|---|---|
| ModernBERT vs. Pythia | 10/10 | 15/15 | 0/15 |
| GPT-2 vs. BART | 10/10 | 0/14 | 0/14 |
| GPT-2 vs. Pythia | 7/10 | 0/11 | 0/11 |

*Each model uses a token’s ID to look up its embedding in the corresponding row of its own embedding matrix. The fractions show exact matches across words for tokenization and across distinct shared tokens for IDs and embeddings.*

[View the full experiment, reproduction commands, and results](experiments/ze/README.md).

### Experiment 2 — [A Word Families](experiments/a-word-families/README.md)

**Phase:** 1 — Lexical Mapping

**Selection criteria:** 10 word families whose base words begin with `a` and can function as verbs.

**Base words:** `absorb, accept, act, adopt, align, answer, appear, appoint, arm, ask`

**Research question**

How often does each tokenizer preserve a base word’s token sequence in its inflected forms and derived words?

The [BAWF search script](scripts/search_bawf.py) retrieved [499 records](experiments/a-word-families/families.json) for the [10 selected bases](experiments/a-word-families/bases.txt). Model extraction has not started.

### Experiment 3 — [Synonyms](experiments/synonyms/README.md)

**Phase:** 1 — Lexical Mapping · **Status:** Synonym links under review

**Research question**

Within each model, how does embedding similarity to *emotion* change from direct synonyms to synonyms of those synonyms?

The [full vocabulary](experiments/synonyms/synonyms.json) contains **1,282 distinct words**, including *emotion* and all 46 direct synonyms. Both steps retain only *strongest* and *strong* synonyms. The path *emotion → zeal → zest* connects two words from Experiment 1.

| Selection | Count |
|---|---:|
| Reference word (*emotion*) | 1 |
| Direct synonyms (23 strongest, 23 strong) | 46 |
| Additional distinct words | 1,235 |
| **Total distinct words** | **1,282** |

## Reproducing the Environment

The project pins Python 3.12.10 in `.python-version`. The commands below assume uv is installed for the Python interpreter you invoke with `python`. If you installed uv as a standalone tool, replace `python -m uv` with `uv`.

From the repository root, install the locked dependencies and prepare WordNet.

```sh
python -m uv sync --locked
python -m uv run --locked scripts/prepare_wordnet.py
```

The script downloads WordNet into the virtual environment if needed and checks the archive and corpus version against [inputs.toml](inputs.toml).

### Loading a Model

Specify a checkpoint name to load a model in evaluation mode. The first run for each model downloads its tokenizer and weights.

[inputs.toml](inputs.toml) pins model and tokenizer revisions for all six study models.

```sh
python -m uv run --locked scripts/load_model.py bge-base-en-v1.5
python -m uv run --locked scripts/load_model.py modernbert-base
python -m uv run --locked scripts/load_model.py gpt2
python -m uv run --locked scripts/load_model.py pythia-160m
python -m uv run --locked scripts/load_model.py bart-base
python -m uv run --locked scripts/load_model.py t5-base
```
