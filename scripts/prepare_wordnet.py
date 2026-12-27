"""Prepare and verify the project's WordNet corpus."""

import hashlib
import sys
import tomllib
from pathlib import Path

import nltk


def main():
    inputs_path = Path(__file__).resolve().parents[1] / "inputs.toml"
    inputs = tomllib.loads(inputs_path.read_text(encoding="utf-8"))
    expected = inputs["wordnet"]
    data = Path(sys.prefix) / "nltk_data"
    archive = data / "corpora" / "wordnet.zip"
    if not archive.exists():
        nltk.download("wordnet", download_dir=str(data), raise_on_error=True)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError(f"WordNet checksum mismatch for {archive}")
    nltk.data.path[:] = [str(data)]
    version = nltk.corpus.wordnet.get_version()
    if version != expected["version"]:
        raise ValueError(f"Unexpected WordNet version {version}")
    print(f"Verified WordNet {version} at {archive}")


if __name__ == "__main__":
    main()
