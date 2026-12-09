"""Package the acoustic corpus, with recording-level splits and auditable targets."""
import csv
import json
import math
import sqlite3
import tempfile
from pathlib import Path

import soundfile as sf

from acoustics import ROOT, PAUSE_CONTEXT_FEATURES, SYLLABLE_FEATURES
from experiment import OUT, TEST, make_record, parse, read_reference
from speaker_turns import add_speaker_turns

DATA = ROOT / "data"
DEST = DATA / "corpus_v1.sqlite3"
TASKS = {"syllables": SYLLABLE_FEATURES, "boundaries": PAUSE_CONTEXT_FEATURES}


def schema(db):
    db.executescript(f"""
        PRAGMA foreign_keys=ON;
        PRAGMA user_version=1;
        CREATE TABLE recordings(record_id INTEGER PRIMARY KEY, split TEXT NOT NULL,
            audio TEXT NOT NULL, annotation TEXT NOT NULL, audio_seconds REAL NOT NULL);
        CREATE TABLE segments(segment_id TEXT PRIMARY KEY, record_id INTEGER NOT NULL REFERENCES recordings,
            scope TEXT NOT NULL, transcription_source TEXT NOT NULL, marked_text TEXT NOT NULL,
            plain_text TEXT NOT NULL, start_s REAL NOT NULL, end_s REAL NOT NULL);
        CREATE TABLE words(word_id TEXT PRIMARY KEY, segment_id TEXT NOT NULL REFERENCES segments,
            word_index INTEGER NOT NULL, text TEXT NOT NULL, char_offset INTEGER NOT NULL,
            start_s REAL NOT NULL, end_s REAL NOT NULL, issues TEXT NOT NULL, spelling_aligned INTEGER NOT NULL);
        CREATE TABLE syllables(word_id TEXT NOT NULL REFERENCES words, nucleus_index INTEGER NOT NULL,
            phone TEXT NOT NULL, start_s REAL NOT NULL, end_s REAL NOT NULL, char_offset INTEGER,
            page_mark TEXT, target INTEGER CHECK(target IN (0,1)),
            {', '.join(f'"{f}" REAL NOT NULL' for f in SYLLABLE_FEATURES)}, PRIMARY KEY(word_id,nucleus_index));
        CREATE TABLE boundaries(word_id TEXT PRIMARY KEY REFERENCES words,
            right_word_id TEXT NOT NULL REFERENCES words, page_mark INTEGER NOT NULL, page_target INTEGER,
            heard_pause TEXT, review_file TEXT, review_item INTEGER, review_note TEXT,
            target INTEGER CHECK(target IN (0,1)), target_source TEXT,
            {', '.join(f'"{f}" REAL' for f in PAUSE_CONTEXT_FEATURES)});
    """)
    for task, fields in TASKS.items():
        ids = "t.nucleus_index" if task == "syllables" else "t.right_word_id"
        features = ", ".join(f't."{f}"' for f in fields)
        for split in ("train", "test"):
            db.execute(f"""CREATE VIEW {split}_{task} AS
                SELECT r.record_id, w.segment_id, t.word_id, {ids}, {features}, t.target
                FROM {task} t JOIN words w USING(word_id) JOIN segments s USING(segment_id)
                JOIN recordings r USING(record_id) WHERE r.split='{split}' AND t.target IS NOT NULL""")


def insert(db, table, values):
    db.execute(f"INSERT INTO {table} VALUES ({','.join('?' for _ in values)})", values)


def recordings(db):
    folder = ROOT / "Dataset/Dataset"
    files = [p for p in folder.iterdir() if p.suffix.lower() in {".mp3", ".png", ".pdf"}]
    grouped = {}
    for path in files:
        n = int(path.name.split("_", 1)[0])
        grouped.setdefault(n, []).append(path)
    if set(grouped) != set(range(1, 47)):
        raise ValueError("Expected recording numbers 1 through 46")
    for n, paths in sorted(grouped.items()):
        audio, = (p for p in paths if p.suffix.lower() == ".mp3")
        page, = (p for p in paths if p.suffix.lower() != ".mp3")
        insert(db, "recordings", (n, "test" if n in TEST else "train",
               audio.relative_to(ROOT).as_posix(), page.relative_to(ROOT).as_posix(), sf.info(audio).duration))


def passages():
    last_end = {}
    for filename, folder, kind in (
        ("reference.txt", "alignments", "initial"),
        ("pause_excerpts.txt", "pause_alignments", "train_pause"),
        ("pause_holdout.txt", "pause_holdout_alignments", "test_pause"),
        ("corpus_continuations.txt", None, "continuation"),
    ):
        pages = read_reference(filename)
        if kind == "initial" and set(pages) != set(range(1, 47)):
            raise ValueError("Expected 46 initial transcripts")
        for n, page in sorted(pages.items()):
            if kind != "initial" and (n in TEST) != (kind == "test_pause"):
                raise ValueError(f"Incorrect split for {filename}, recording {n}")
            parts = [page] if kind == "initial" else page.split("\n\n")
            for i, marked in enumerate(parts, 1):
                if folder:
                    stem = str(n) if kind == "initial" else f"{n}-{i}"
                    rec = json.loads((OUT / folder / f"{stem}.json").read_text(encoding="utf-8"))
                else:
                    rec = make_record(n, marked, after=last_end[n])
                plain, words = parse(marked)
                actual = rec["words"]
                if rec["id"] != n or rec["text"] != plain or len(words) != len(actual):
                    raise ValueError(f"Stale alignment for {n} in {filename}")
                for expected, aligned in zip(words, actual, strict=True):
                    for field in ("text", "offset", "pause", "endline", "marks"):
                        if field == "marks":
                            ok = expected[field] == {int(k): v for k, v in aligned[field].items()}
                        else:
                            ok = expected[field] == aligned[field]
                        if not ok:
                            raise ValueError(f"Stale {field} for {n}, {aligned['text']}")
                if actual[0]["start"] < last_end.get(n, 0) - 0.0001:
                    raise ValueError(f"Overlapping passages for {n}")
                last_end[n] = actual[-1]["end"]
                yield f"{n}-{kind}-{i}", filename, marked, rec


def load_reviews():
    decisions = {}
    for filename in ("pause_listening_review.csv", "pause_blind_review.csv", "internal_pause_blind_review.csv"):
        with (DATA / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                n = int(row["record_id"])
                key = n, row["left"], row["left_end_s"], row["right"]
                if key in decisions or (n in TEST) != ("blind" in filename):
                    raise ValueError(f"Duplicate or misplaced review {key}")
                if row["heard_pause"] not in {"0", "1", "unsure"}:
                    raise ValueError(f"Unknown listening label for {key}")
                decisions[key] = filename, row
    return decisions


def feature_values(row, fields):
    values = tuple(row[f] for f in fields)
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite acoustic feature")
    return values


def add_segment(db, segment, filename, marked, rec, reviews, matched):
    n, words = rec["id"], rec["words"]
    audio, duration = db.execute("SELECT audio,audio_seconds FROM recordings WHERE record_id=?", (n,)).fetchone()
    if Path(audio).name != rec["audio"] or words[-1]["end"] > duration + .01:
        raise ValueError(f"Audio mismatch for {segment}")
    scope = rec.get("annotation_scope", "syllables_and_pauses")
    insert(db, "segments", (segment, n, scope, filename, marked, rec["text"], words[0]["start"], words[-1]["end"]))
    ids = [f"{segment}-w{i}" for i in range(len(words))]
    for i, w in enumerate(words):
        insert(db, "words", (ids[i], segment, i, w["text"], w["offset"], w["start"], w["end"],
               json.dumps(w["issues"]), w["spelling_aligned"]))
        marks = {int(k): v for k, v in w["marks"].items()}
        for j, s in enumerate(w["nuclei"]):
            char = s["char"]
            mark = marks.get(char, "") if scope != "pause_only" and w["spelling_aligned"] else None
            if scope == "pause_only" and s["label"] is not None:
                raise ValueError(f"Syllable target on a pause-only passage: {segment}")
            insert(db, "syllables", (ids[i], j, s["phone"], s["start"], s["end"], char, mark,
                   s["label"], *feature_values(s, SYLLABLE_FEATURES)))
    for i, (w, right) in enumerate(zip(words, words[1:])):
        page = w["pause_label"]
        target, source = page, "page" if page is not None else None
        key = n, w["text"], f"{w['end']:.2f}", right["text"]
        heard = file = item = note = None
        if key in reviews:
            file, row = reviews[key]
            if (key in matched or page is None or
                ("page_pause" in row and int(row["page_pause"]) != page) or
                ("right_start_s" in row and float(row["right_start_s"]) != right["start"])):
                raise ValueError(f"Stale or ambiguous listening decision for {key}")
            matched.add(key)
            heard, item, note = row["heard_pause"], int(row["item"]), row.get("note")
            target = None if heard == "unsure" else int(heard)
            source = "unsure" if target is None else "listening"
        features = (feature_values(w["boundary"], PAUSE_CONTEXT_FEATURES) if "boundary" in w
                    else (None,) * len(PAUSE_CONTEXT_FEATURES))
        if target is not None and None in features:
            raise ValueError(f"Missing features for {key}")
        insert(db, "boundaries", (ids[i], ids[i+1], int(w["pause"]), page, heard, file,
               item, note, target, source, *features))


def build():
    reviews = load_reviews()
    matched = set()
    with tempfile.TemporaryDirectory(dir=DATA) as stage:
        path = Path(stage) / DEST.name
        db = sqlite3.connect(path)
        try:
            with db:
                schema(db)
                recordings(db)
                for segment, filename, marked, rec in passages():
                    add_segment(db, segment, filename, marked, rec, reviews, matched)
                if reviews.keys() != matched:
                    raise ValueError(f"Missing reviewed boundaries: {reviews.keys() - matched}")
                add_speaker_turns(db)
                for split in ("train", "test"):
                    for task in TASKS:
                        print(split, task, db.execute(f"SELECT count(*),sum(target) FROM {split}_{task}").fetchone())
        finally:
            db.close()
        path.replace(DEST)


if __name__ == "__main__":
    build()
