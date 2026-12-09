"""Align training-only continuations without changing the historical evaluation corpus."""
import json
import tempfile
from pathlib import Path

from acoustics import ROOT
from build_corpus import load_reviews
from build_rich_examples import DEST, recording_examples
from experiment import TEST, read_reference

EXT = ROOT / "data/rich_extensions.jsonl"
RECOVERED = ROOT / "data/rich_recovered.jsonl"


def recover():
    known = {(r["record"], r["passage"], r["word"], r["char"])
             for line in DEST.read_text(encoding="utf-8").splitlines()
             for r in [json.loads(line)] if r["task"] == "syllable"}
    reviews = load_reviews()
    with tempfile.TemporaryDirectory(dir=EXT.parent) as temp:
        pending = Path(temp)/RECOVERED.name
        with pending.open("w", encoding="utf-8") as out:
            for n, page in read_reference("rich_pdf_reference.txt").items():
                if n in TEST:
                    continue
                for r in recording_examples(n,page,reviews,extended_spelling=True):
                    if r["task"] == "syllable" and (n,r["passage"],r["word"],r["char"]) not in known:
                        out.write(json.dumps(r,allow_nan=False)+"\n")
        pending.replace(RECOVERED)


def main():
    originals = read_reference("rich_dialogues.txt")
    extensions = read_reference("rich_extensions.txt")
    if set(extensions) & TEST or not extensions.keys() <= originals.keys():
        raise ValueError("Continuations must extend existing training dialogues only")
    reviews = load_reviews()
    with tempfile.TemporaryDirectory(dir=EXT.parent) as temp:
        pending = Path(temp) / EXT.name
        with pending.open("w", encoding="utf-8") as out:
            for n, tail in extensions.items():
                prefix = originals[n]
                offset = len(prefix.split("\n\n"))
                rows = [r for r in recording_examples(n, prefix+"\n\n"+tail, reviews) if r["passage"] > offset]
                if not rows:
                    raise ValueError(f"No usable rows in {n}")
                for r in rows:
                    out.write(json.dumps(r, allow_nan=False)+"\n")
                print(n, len(rows), flush=True)
        pending.replace(EXT)


if __name__ == "__main__":
    main()
    recover()
