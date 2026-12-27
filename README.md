# From Words to Weights

A computational linguistics study of lexical meaning across encoder, decoder, and encoder-decoder architectures, examining how embeddings, activations, and attention relate words to their WordNet definitions.

## Research Question

How is the relationship between a word and its meaning represented computationally, and how does that relationship vary across Transformer architectures?

## Models

Four pretrained, open-weight models under 300 million parameters, representing three architectural families.

| Model | Architecture | Parameters |
|---|---|---:|
| [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) | Encoder | 150M |
| [Gemma 3](https://huggingface.co/google/gemma-3-270m) | Decoder | 270M |
| [BART](https://huggingface.co/facebook/bart-base) | Encoder-decoder | 139M |
| [T5](https://huggingface.co/google-t5/t5-base) | Encoder-decoder | 223M |

## Lexical Reference

[Princeton WordNet 3.0](https://wordnet.princeton.edu/), accessed through [NLTK](https://www.nltk.org/howto/wordnet.html), provides a shared vocabulary of definitions, word senses, and semantic relationships.

- 155,287 unique lexical strings
- 117,659 synsets
- 206,941 word-sense pairs

## Experimental Design

Each architecture offers a different perspective on lexical meaning.

### Encoder — A and A′

Examine a word and its corresponding definition independently, comparing their internal representations across layers.

### Decoder — A → B

Trace the computational progression from a word to its supplied definition through teacher forcing, examining successive token predictions.

### Encoder-Decoder — A and A′, A → B

Investigate both representational relationships and sequential computation, examining how cross-attention connects the encoder and decoder.

## Computational Analysis

- Tokenization and vocabulary
- Model weights and embedding matrices
- Contextualized representations
- Layer-by-layer activations
- Attention and cross-attention patterns
- Token probability distributions

## Scope

This exploratory study examines pretrained models through forward passes without free-form generation or parameter updates. Original weights remain unchanged throughout the investigation.

## Reproducing the environment

The project pins Python 3.12.10 in `.python-version`. The commands below assume uv is installed for the Python interpreter you invoke with `python`. If you installed uv as a standalone tool, replace `python -m uv` with `uv`.

From the repository root, install the locked dependencies and prepare WordNet.

```sh
python -m uv sync --locked
python -m uv run --locked scripts/prepare_wordnet.py
```

The script downloads WordNet into the virtual environment if needed and checks the archive and corpus version against [inputs.toml](inputs.toml). The same file pins the Hugging Face revisions for each model and its tokenizer.

### Loading a model

Specify a checkpoint name to load a model in evaluation mode. The first run for each model downloads its tokenizer and weights.

Before downloading [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m), sign in to Hugging Face and accept the terms on the model page. Once you have access, run `python -m uv run --locked hf auth login` with the same account. You can check the active account with `python -m uv run --locked hf auth whoami`.

```sh
python -m uv run --locked scripts/load_model.py modernbert-base
python -m uv run --locked scripts/load_model.py gemma-3-270m
python -m uv run --locked scripts/load_model.py bart-base
python -m uv run --locked scripts/load_model.py t5-base
```
