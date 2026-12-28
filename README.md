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

## Phase 2 — Lexical Reference

[Princeton WordNet 3.0](https://wordnet.princeton.edu/), accessed through [NLTK](https://www.nltk.org/howto/wordnet.html), provides a shared vocabulary of definitions, word senses, and semantic relationships.

- 155,287 unique lexical strings
- 117,659 synsets
- 206,941 word-sense pairs

### Experimental Design

Each architecture offers a different perspective on lexical meaning.

#### Encoder — A and A′

Examine a word and its corresponding definition independently, comparing their internal representations across layers.

#### Decoder — A → B

Trace the computational progression from a word to its supplied definition through teacher forcing, examining successive token predictions.

#### Encoder-Decoder — A and A′, A → B

Investigate both representational relationships and sequential computation, examining how cross-attention connects the encoder and decoder.

## Experiments

### Experiment 1 — Ze

**Phase:** 1 — Lexical Mapping

**Selection criteria:** 10 words, 4–7 letters, beginning with `ze`.

**Word list:** `zeal, zealous, zebra, zenith, zephyr, zero, zeroed, zeros, zest, zesty`

**Research question**

Within each model, do words from different morphological families share the same token `ze`?

The ten words form six groups for this analysis. Each group counts once if at least one member contains the exact token `ze`. For example, *zeal* and *zealous* count as two words but one family.

| Family | Words in the experiment |
|---|---|
| zeal | zeal, zealous |
| zest | zest, zesty |
| zero | zero, zeros, zeroed |
| zebra | zebra |
| zenith | zenith |
| zephyr | zephyr |

#### Running Experiment 1

From the repository root, run the following command with the locked environment. WordNet is unnecessary for this phase.

```sh
python -m uv run --locked scripts/lexical_mapping.py experiments/ze/ze.txt --output-root experiments/ze/results
```

The script requires a [word list](experiments/ze/ze.txt) with one lowercase word per line and an output directory. It loads one pinned model at a time and writes a JSON file for each word and model. Rerunning the command replaces matching files in [experiments/ze/results/](experiments/ze/results/).

Run [check_ze.py](scripts/check_ze.py) to count matching words and families in the saved results. The script checks that the token ID matches across words within each model. It does not reload the models.

```sh
python -m uv run --locked scripts/check_ze.py
```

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

##### Zeal and Zephyr

The table shows one model from each architecture that tokenized `ze` separately in both [*zeal*](experiments/ze/results/zeal/) and [*zephyr*](experiments/ze/results/zephyr/).

| Architecture | Model | zeal | zephyr |
|---|---|---|---|
| Encoder | ModernBERT | **`ze`** `al` | **`ze`** `ph` `yr` |
| Decoder | Pythia | **`ze`** `al` | **`ze`** `ph` `yr` |
| Encoder-decoder | T5 | `▁` **`ze`** `al` | `▁` **`ze`** `phy` `r` |

Within each of these models, both words shared the same `ze` token ID. All 768 values in its raw input embedding matched exactly between the two words.

[View the raw experimental data](experiments/ze/results/) (`experiments/ze/results/`)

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
