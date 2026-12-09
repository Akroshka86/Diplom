"""Align typed marks to actual nuclei and word boundaries. Never infer a gold sign from F0."""
import json
import re
import tempfile
from pathlib import Path

from acoustics import ROOT, PAUSE_CONTEXT_FEATURES, extract, read_audio, tokenize
from build_corpus import load_reviews
from experiment import anchors, make_record, read_reference
from prosody_marks import FEATURES, MARKS

DEST = ROOT / "data/rich_examples.jsonl"


def decode(passage):
    plain, offsets = "", {}
    for part in re.split(r"(\[[A-Z0-9+]+\])", passage):
        if part.startswith("["):
            code = part[1:-1]
            if code not in MARKS:
                raise ValueError(f"Unknown code: {code}")
            offsets.setdefault(len(plain), []).append(code)
        else:
            plain += part
    words = tokenize(plain)
    marks, pauses = {}, {}
    for pos, codes in offsets.items():
        for code in codes:
            if code in ("P1","P2","P3"):
                idx = max(i for i,w in enumerate(words) if w["offset"]+len(w["text"]) <= pos)
                if idx in pauses:
                    raise ValueError(f"Duplicate pause: {plain[pos-18:pos+12]}")
                pauses[idx] = code
            else:
                i = next(i for i,w in enumerate(words) if w["offset"] <= pos < w["offset"]+len(w["text"]))
                char = pos-words[i]["offset"]
                word_marks = marks.setdefault(i, {})
                combined = word_marks[char]+"+"+code if char in word_marks else code
                if combined not in MARKS:
                    raise ValueError(f"Unexpected combination: {combined}")
                word_marks[char] = combined
    return plain, marks, pauses


def recover_spelling(words):
    entries = (ROOT / "data/extra_syllables.txt").read_text(encoding="utf-8").split()
    splits = {w.replace("-",""):w.split("-") for w in entries}
    for w in words:
        parts = splits.get(w["key"], [])
        nuclei = w["nuclei"]
        if len(parts) == len(nuclei) and nuclei and all(n["char"] is None for n in nuclei):
            char = 0
            for n, part in zip(nuclei, parts, strict=True):
                n["char"] = char
                char += len(part)


def recording_examples(n, page, reviews, *, extended_spelling=False):
    words = []
    for part, passage in enumerate(page.split("\n\n"), 1):
        plain, marks, pauses = decode(passage)
        annotated = re.sub(r"\[P[123]\]", "|", passage)
        annotated = re.sub(r"\[[A-Z0-9+]+\]", "", annotated)
        r = make_record(n, annotated, words[-1]["end"] if words else 0.)
        if r["text"] != plain:
            raise ValueError("Text offsets changed")
        for i, w in enumerate(r["words"]):
            w.update(part=part, index=i, typed=marks.get(i, {}), degree=pauses.get(i, "none"))
            words.append(w)
    # Restore acoustic context across alignment chunks, including long pauses.
    extract(read_audio(ROOT / "Dataset/Dataset" / r["audio"]), words, contours=True)
    if extended_spelling:
        recover_spelling(words)
    asr = json.loads((ROOT / f"data/asr/{n}.json").read_text(encoding="utf-8"))
    candidates, mapping, _, _ = anchors(words, asr)
    for i,w in enumerate(words):
        if w["issues"]:
            continue
        base = dict(record=n, passage=w["part"], word=w["index"], text=w["text"], start=w["start"], end=w["end"])
        ns = w["nuclei"]
        chars = {s["char"] for s in ns}
        if None not in chars and w["typed"].keys() <= chars:
            for s in ns:
                yield dict(base, task="syllable", char=s["char"], target=w["typed"].get(s["char"],"none"),
                           features={f:s[f] for f in (*FEATURES, "descending_steps")})
        if i+1 == len(words) or "boundary" not in w or words[i+1]["issues"]:
            continue
        nxt = words[i+1]
        if w["part"] != nxt["part"]:
            j = mapping.get(i)
            if (j is None or mapping.get(i+1) != j+1 or
                list(candidates[j][1:]) != w["asr_interval"] or list(candidates[j+1][1:]) != nxt["asr_interval"]):
                continue
        elif w["pause_label"] is None:
            continue
        page_degree = w["degree"]
        target = page_degree
        heard = None
        for (rec,left,time,right), (_, decision) in reviews.items():
            if rec != n or left != w["text"] or right != nxt["text"] or abs(float(time)-w["end"]) > .25:
                continue
            if heard is not None:
                raise ValueError("Ambiguous listening review")
            heard = decision["heard_pause"]
            if heard == "0":
                target = "none"
            elif heard == "unsure":
                target = None
            elif decision.get("note","").startswith("Очень короткая"):
                target = "P1"
            elif page_degree == "none":
                target = "ungraded"
        if w["part"] != nxt["part"] and page_degree == "none" and heard is None:
            # A new excerpt or turn without a printed sign provides no boundary supervision.
            continue
        yield dict(base, task="pause", right=nxt["text"], target=target, page_degree=page_degree, heard=heard,
                   features={f:w["boundary"][f] for f in PAUSE_CONTEXT_FEATURES})


def build():
    reviews = load_reviews()
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        pending = Path(temp)/DEST.name
        with pending.open("w", encoding="utf-8") as out:
            seen = set()
            for filename in ("rich_dialogues.txt", "rich_pdf_reference.txt", "rich_remaining.txt"):
                for n, page in sorted(read_reference(filename).items()):
                    if n in seen:
                        raise ValueError(f"Duplicate detailed transcription for recording {n}")
                    seen.add(n)
                    rows = list(recording_examples(n, page, reviews))
                    if {row["task"] for row in rows} != {"pause", "syllable"}:
                        raise ValueError(f"Missing usable examples for recording {n}")
                    for row in rows:
                        out.write(json.dumps(row, allow_nan=False)+"\n")
                    print(f"Aligned {n}", flush=True)
            if seen != set(range(1, 47)):
                raise ValueError("Expected detailed transcriptions for recordings 1 through 46")
        pending.replace(DEST)


if __name__ == "__main__":
    build()
