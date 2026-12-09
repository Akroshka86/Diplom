"""Pair IViE expert prominence points with reliably aligned vowel nuclei."""
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from acoustics import ROOT, RATE, align, extract, read_audio, tokenize
from prosody_marks import FEATURES
from tools.download_ivie import BASE, CACHE, NOTICE

DATA = ROOT / "data/ivie"
EXAMPLES = DATA / "prominence.jsonl"
# Controlled prompts in the order specified by the corpus documentation.
PROMPTS = {
    "dec": ("We live in Ealing", "You remembered the lilies", "We arrived in a limo",
            "They are on the railings", "We were in yellow", "He is on the lilo",
            "You are feeling mellow", "We were lying"),
    "dqu": ("He is on the lilo", "You remembered the lilies", "You live in Ealing"),
    "yno": ("May I lean on the railings", "May I leave the meal early", "Will you live in Ealing"),
    "whq": ("Where is the manual", "When will you be in Ealing", "Why are we in a limo"),
    "coo": ("Are you growing limes or lemons", "Is his name Miller or Mailer",
            "Did you say mellow or yellow", "Do you live in Ealing or Reading", "Did he say lino or lilo"),
}


def points(path):
    content = path.read_text(encoding="latin1")
    _, delimiter, labels = content.partition("\n#\n")
    if not delimiter:
        raise ValueError(f"Unknown xlabel header: {path.name}")
    times = []
    for line in labels.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or fields[2] not in {"P", "%"}:
            return [], "hesitation or ambiguous annotation"
        if fields[2] == "P":
            times.append(float(fields[0]))
    return times, "" if times else "no prominence annotation"


def examples(signal, times, prompt, file_id):
    words = align(signal, tokenize(prompt))
    nuclei = [(word, nucleus) for word in words for nucleus in word["nuclei"]]
    if any(not w["nuclei"] for w in words):
        return [], "word without aligned vowel"
    marked = set()
    for time in times:
        candidates = [i for i, (_, n) in enumerate(nuclei)
                      if n["start"] - .03 <= time <= n["end"] + .03]
        if len(candidates) != 1 or candidates[0] in marked:
            return [], "prominence outside a unique aligned vowel"
        marked.add(candidates[0])
    extract(signal, words, contours=True)
    return [dict(source="IViE", recording=file_id, word=w["text"], start=n["start"], end=n["end"],
                 prominent=i in marked, features={f: n[f] for f in FEATURES})
            for i, (w, n) in enumerate(nuclei)], ""


def main():
    ids = (CACHE / "ids.txt").read_text().splitlines()
    if len(set(ids)) != 396 or len(ids) != 396:
        raise ValueError("Incomplete pilot manifest")
    DATA.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CACHE / "conditions.html", DATA / "conditions.html")
    manifest = dict(source=BASE, conditions=NOTICE,
                    citation="E. Grabe and B. Post (2002). The transcribed IViE corpus. University of Oxford Phonetics Laboratory.",
                    manual_tier="pms", tolerance_seconds=.03, files={})
    waveforms = set()
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=DATA) as directory:
        pending = Path(directory) / EXAMPLES.name
        with pending.open("w", encoding="utf-8") as out:
            for file_id in ids:
                region, key, speaker = file_id.split("-")
                category, index = re.fullmatch(r"([a-z]+)(\d+)", key).groups()
                prompt = PROMPTS[category][int(index) - 1]
                wav = CACHE / "audio" / (file_id + ".wav")
                pms = CACHE / "labels" / (file_id + ".pms")
                signal = read_audio(wav)
                digest = hashlib.sha256(signal.tobytes()).hexdigest()
                times, reason = points(pms)
                rows = []
                if digest in waveforms:
                    reason = "duplicate waveform"
                if not reason:
                    try:
                        rows, reason = examples(signal, times, prompt, file_id)
                    except RuntimeError as err:
                        reason = f"alignment failure: {err}"
                waveforms.add(digest)
                manifest["files"][file_id] = dict(prompt=prompt, speaker=f"{region}-{speaker}",
                    wav_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                    labels_sha256=hashlib.sha256(pms.read_bytes()).hexdigest(),
                    seconds=len(signal)/RATE, points=times, rows=len(rows), exclusion=reason)
                counts[reason or "used"] += 1
                for row in rows:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
        if not counts["used"]:
            raise ValueError("No compatible annotations")
        pending.replace(EXAMPLES)
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(counts, flush=True)


if __name__ == "__main__":
    main()
