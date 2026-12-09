"""Fit the expanded acoustic annotator, comparing on exactly the v1 examples."""
import sqlite3
from contextlib import closing

from acoustics import SYLLABLE_FEATURES, PAUSE_CONTEXT_FEATURES
from build_corpus_v2 import DEST
from experiment import save
from train_corpus_baseline import compare
from word_features import WORD_FIELDS, BOUNDARY_FIELDS


def main():
    model, report = {"acoustic_version": 2}, {}
    with closing(sqlite3.connect(DEST.as_uri() + "?mode=ro", uri=True)) as db:
        # Speaker changes have no supervised pause targets in this corpus.
        for key, task, base, extra in (
            ("stress", "syllables_v2", SYLLABLE_FEATURES, WORD_FIELDS),
            ("pause", "boundaries_v2", PAUSE_CONTEXT_FEATURES, tuple(f for f in BOUNDARY_FIELDS if f != "speaker_change")),
        ):
            model[key], report[key] = compare(db, task, base + extra, base, expanded=True)
            print(key, {v: report[key][v]["test"] for v in ("baseline", "full")})
    save("model_corpus_v2.json", model)
    save("evaluation_corpus_v2.json", report)


if __name__ == "__main__":
    main()
