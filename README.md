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

### Experiment 1 — Ze

**Selection criteria:** 10 words, 4–7 letters, beginning with `ze`.

**Word list:** zeal, zealous, zest, zesty, zero, zeros, zeroed, zebra, zenith, zephyr

**Research question**

How consistently do the six models represent the shared character sequence `ze` as an independent token?

For example, if *zeal* and *zebra* share the same `ze` token ID within a model, their corresponding raw token embedding vectors will be numerically identical across all 768 dimensions.

#### Output Structure

Each word has its own directory containing one JSON file per model.

```text
Z/
├── zeal/
│   ├── bart.json
│   ├── bge-base.json
│   ├── gpt2.json
│   ├── modernbert.json
│   ├── pythia.json
│   └── t5.json
├── zealous/
├── zebra/
├── zenith/
├── zephyr/
├── zero/
├── zeroed/
├── zeros/
├── zest/
└── zesty/
```

Each JSON file contains the word, model identifier, tokens, token IDs, and the 768-dimensional input embedding vector for each token.

The expected output is **60 JSON files** across 10 words and 6 models.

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
