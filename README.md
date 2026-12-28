# From Words to Weights

A computational linguistics study of lexical meaning across encoder, decoder, and encoder-decoder architectures, examining how embeddings, activations, and attention relate words to their WordNet definitions.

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

The script downloads WordNet into the virtual environment if needed and checks the archive and corpus version against [inputs.toml](inputs.toml).

### Loading a model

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
