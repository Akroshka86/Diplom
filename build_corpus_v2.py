"""Extend the v1 SQLite corpus from aligned intervals and the original recordings."""
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from acoustics import ROOT, extract, read_audio
from build_corpus import DEST as SOURCE
from word_features import BOUNDARY_FIELDS, WORD_FIELDS, apply_role_profiles

DEST = SOURCE.with_name("corpus_v2.sqlite3")


def load_words(db, segment):
    rows = db.execute("""SELECT w.word_id,w.text,w.start_s,w.end_s,w.issues,
            CASE WHEN s.status='page' THEN s.role_id END,s.gap_before
        FROM words w LEFT JOIN train_word_speakers s USING(word_id)
        WHERE w.segment_id=? ORDER BY w.word_index""", (segment,))
    words = []
    for wid, text, start, end, issues, role, gap in rows:
        nuclei = [dict(start=s, end=e) for s,e in db.execute(
            "SELECT start_s,end_s FROM syllables WHERE word_id=? ORDER BY nucleus_index", (wid,))]
        words.append(dict(word_id=wid, key=text.lower(), start=start, end=end,
                          issues=json.loads(issues), role_id=role, gap_before=gap, nuclei=nuclei))
    return words


def populate(db):
    db.execute("PRAGMA user_version=2")
    for table, fields, parent in (("word_acoustics", WORD_FIELDS, "words"),
                                  ("boundary_acoustics", BOUNDARY_FIELDS, "boundaries")):
        db.execute(f"CREATE TABLE {table}(word_id TEXT PRIMARY KEY REFERENCES {parent}(word_id), "
                   + ", ".join(f"{f} REAL" for f in fields) + ")")
    for rec, path in db.execute("SELECT record_id,audio FROM recordings ORDER BY record_id"):
        signal = read_audio(ROOT / path)
        recording_words = []
        for segment, in db.execute("SELECT segment_id FROM segments WHERE record_id=? ORDER BY start_s", (rec,)):
            words = load_words(db, segment)
            extract(signal, words, extended=True)
            recording_words.extend(words)
            for w in words[:-1]:
                b = w.get("boundary", {})
                db.execute("INSERT INTO boundary_acoustics VALUES (?,?,?,?,?)",
                           (w["word_id"], *(b.get(f) for f in BOUNDARY_FIELDS)))
        apply_role_profiles(recording_words)
        for w in recording_words:
            values = [w["word_id"], *(w["measurements"][f] for f in WORD_FIELDS)]
            db.execute(f"INSERT INTO word_acoustics VALUES ({','.join('?' for _ in values)})", values)
    for split in ("train", "test"):
        for task, table, fields in (("syllables", "word_acoustics", WORD_FIELDS),
                                    ("boundaries", "boundary_acoustics", BOUNDARY_FIELDS)):
            base = f"{split}_{task}"
            db.execute(f"CREATE VIEW {base}_v2 AS SELECT v.*, {', '.join('a.'+f for f in fields)} "
                       f"FROM {base} v JOIN {table} a USING(word_id)")
            old, new = (db.execute(f"SELECT count(*) FROM {v}").fetchone()[0] for v in (base, base+"_v2"))
            if old != new:
                raise ValueError(f"Lost examples in {base}")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Broken corpus references")


def build():
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        path = Path(temp) / DEST.name
        with closing(sqlite3.connect(path)) as db:
            with closing(sqlite3.connect(SOURCE.as_uri() + "?mode=ro", uri=True)) as src:
                src.backup(db)
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                populate(db)
        path.replace(DEST)


if __name__ == "__main__":
    build()
