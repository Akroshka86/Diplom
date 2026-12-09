"""Transfer only explicitly documented nuclear contour shapes from the IViE tone tier."""
import json
from collections import Counter, defaultdict

from acoustics import align, read_audio, syllable_offsets, tokenize
from build_ivie import CACHE, DATA, EXAMPLES
from transcript_context import contextualize, word_context

TONES = DATA / "nuclear_contours.jsonl"


def events(path):
    labels = path.read_text(encoding="latin1").split("\n#\n", 1)[1]
    return [(float(t), label) for line in labels.splitlines() if line.strip()
            for t, _, label in [line.strip().split(maxsplit=2)]]


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["files"]
    grouped = defaultdict(list)
    for line in EXAMPLES.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["prominent"]:
            grouped[row["recording"]].append(row)
    output = []
    for rec, source_rows in grouped.items():
        tone = events(CACHE / "labels" / (rec + ".tns"))
        breaks = [t for t, label in events(CACHE / "labels" / (rec + ".pms")) if label == "%"]
        selected = []
        for (t, accent), (end, boundary) in zip(tone, tone[1:]):
            label = {("H*L","H%"): "FR", ("!H*L","H%"): "FR", ("L*H","L%"): "RF"}.get((accent,boundary))
            if not label or any(t+.05 < b < end-.05 for b in breaks):
                continue
            matches = [r for r in source_rows if r["start"]-.03 <= t <= r["end"]+.03]
            if len(matches) == 1:
                selected.append((matches[0], accent, boundary, t, end, label))
        if not selected:
            continue
        text = manifest[rec]["prompt"] + ("." if "-dec" in rec else "?")
        words = align(read_audio(CACHE / "audio" / (rec+".wav")), tokenize(text))
        ctx = word_context(text, words)
        nuclei = {}
        for w, context in zip(words, ctx, strict=True):
            offsets = syllable_offsets(w["key"], len(w["nuclei"]))
            for n, char in zip(w["nuclei"], offsets):
                nuclei[n["start"],n["end"]] = w, char, context
        for r, accent, boundary, t, end, label in selected:
            location = nuclei.get((r["start"], r["end"]))
            if not location:
                continue
            w, char, context = location
            output.append(dict(source="IViE nuclear contour proxy", recording=rec, text=w["text"],
                start=r["start"], end=r["end"], char=char, accent=accent, boundary=boundary,
                accent_time=t, boundary_time=end, target=label,
                features=contextualize(r["features"], w["key"], char, context)))
    keys = [(r["recording"],r["start"]) for r in output]
    if not output or len(set(keys)) != len(output):
        raise ValueError("Empty or ambiguous transfer set")
    pending = TONES.with_suffix(".tmp")
    pending.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in output), encoding="utf-8")
    pending.replace(TONES)
    print(Counter(r["target"] for r in output))


if __name__ == "__main__":
    main()
