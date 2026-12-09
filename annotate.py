"""Predict prosodic signs from an audio recording and its verbatim transcript."""
import argparse
from html import escape
import json
import math
from bisect import bisect_right
from pathlib import Path
import sys

from acoustics import RATE, ROOT, align, extract, read_audio, tokenize
from prosody_marks import LEGEND, MARKS, choose, syllable_mark


def probability(model, row):
    z = model["intercept"]
    for i, f in enumerate(model["features"]):
        value = row[f]
        if value is None:
            value = model["fill"][i]
        z += model["coefficients"][i]*(value-model["mean"][i])/model["scale"][i]
    return 1/(1+math.exp(-max(-60,min(60,z))))


def render(text, words, model, html):
    marks = {}
    rich = model.get("rich")
    comparison = "tasks" in model
    if comparison:
        from prosody_classifier import predict_marks
        if model.get("transcript_context"):
            from transcript_context import contextualize, word_context
            for w, context in zip(words, word_context(text, words), strict=True):
                if 'boundary' in w:
                    from transcript_context import pause_context
                    w['boundary'].update(pause_context(context))
                w["nuclei"] = [contextualize(n, w["key"], n["char"], context)
                               if n["char"] is not None else n for n in w["nuclei"]]
        nuclei = [n for w in words for n in w["nuclei"] if n["char"] is not None]
        boundaries = [w["boundary"] for w in words if "boundary" in w]
        syllables = iter(predict_marks(model, "syllable", nuclei))
        pauses = iter(predict_marks(model, "pause", boundaries))
    unresolved = []
    for word in words:
        if not word["nuclei"] or any(n["char"] is None for n in word["nuclei"]):
            unresolved.append(word["text"])
        for n in word["nuclei"]:
            if n["char"] is None:
                continue
            if comparison:
                symbol = MARKS[next(syllables)]
            elif rich:
                symbol = MARKS[syllable_mark(rich, n)]
            else:
                symbol = "ˈ" if probability(model["stress"], n) >= model["stress"].get("threshold", .5) else ""
            if symbol:
                marks.setdefault(word["offset"]+n["char"], []).append(symbol)
        if "boundary" in word:
            if comparison:
                symbol = MARKS[next(pauses)]
            elif probability(model["pause"], word["boundary"]) >= model["pause"].get("threshold", .5):
                symbol = MARKS[choose(rich["pause_degree"], word["boundary"])] if rich else "|"
            else:
                symbol = ""
            if not symbol:
                continue
            pos = word["offset"] + len(word["text"])
            while pos < len(text) and text[pos] in ".,!?;:…":
                pos += 1
            marks.setdefault(pos, []).append(" "+symbol)
    out = []
    for i in range(len(text)+1):
        if i in marks:
            for mark in marks[i]:
                out.append(f'<b class="mark">{escape(mark)}</b>' if html else mark)
        if i < len(text):
            out.append(escape(text[i]) if html else text[i])
    body = "".join(out)
    if html:
        body = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Prosodic annotation</title>'
                '<style>body{max-width:65ch;margin:3rem auto;padding:0 1rem;font:18px/1.65 system-ui}'
                'article{white-space:pre-wrap}.mark{color:#a73508}small{color:#555}</style>'
                f'<h1>Prosodic annotation</h1><p lang="ru"><small>{escape(LEGEND) if rich or comparison else "ˈ выделенный слог · | пауза любой степени"}</small></p>'
                f'<article>{body}</article></html>')
    return body, unresolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("transcript", type=Path, help="UTF-8, spoken words only; spell out numbers")
    parser.add_argument("-o", "--output", required=True, type=Path, help=".txt or .html")
    parser.add_argument("--model", default=ROOT/"results/model_improved.joblib", type=Path)
    parser.add_argument("--speaker-lines", type=Path, help="Optional UTF-8 role per nonempty transcript line; - for unknown.")
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".txt", ".html"}:
        parser.error("Choose .txt or .html")
    inputs = [args.transcript, args.audio, args.model]
    if args.speaker_lines:
        inputs.append(args.speaker_lines)
    if args.output.resolve() in {p.resolve() for p in inputs}:
        parser.error("Choose a separate output file")
    text = args.transcript.read_text(encoding="utf-8-sig").strip()
    x = read_audio(args.audio)
    if not 0 <= args.start < (len(x)/RATE if args.end is None else args.end) <= len(x)/RATE + .001:
        parser.error("Invalid audio interval")
    words = align(x, tokenize(text), args.start, args.end)
    if args.model.suffix.lower() == ".joblib":
        import joblib
        model = joblib.load(args.model)
    else:
        model = json.loads(args.model.read_text(encoding="utf-8"))
    extended = model.get("acoustic_version") == 2
    if args.speaker_lines:
        if not extended:
            parser.error("--speaker-lines requires an acoustic_version 2 model")
        roles = args.speaker_lines.read_text(encoding="utf-8-sig").splitlines()
        starts = []
        offset = 0
        for line in text.splitlines(keepends=True):
            if line.strip():
                starts.append(offset)
            offset += len(line)
        if len(roles) != len(starts) or any(not r.strip() for r in roles):
            parser.error("Provide one role per nonempty transcript line, using - for unknown")
        for w in words:
            role = roles[bisect_right(starts, w["offset"])-1].strip()
            w["role_id"] = None if role == "-" else role
    extract(x, words, extended=extended or model.get("improved_features", False), contours="rich" in model or "tasks" in model)
    if model.get("extended_spelling"):
        from build_rich_examples import recover_spelling
        recover_spelling(words)
    if model.get("whisper_features") or model.get("improved_features"):
        from whisper_features import encode_audio, word_vector
        frames = encode_audio(x)
        if model.get("improved_features"):
            from improved_features import enrich
            enrich(x, words, frames)
        for w in words:
            vector = word_vector(frames,w["start"],w["end"])
            for n in w["nuclei"]:
                n.update(vector)
    if extended:
        from word_features import apply_role_profiles
        apply_role_profiles(words)
    body, skipped = render(text, words, model,
                           args.output.suffix.lower()==".html")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(body+"\n", encoding="utf-8")
    if skipped:
        print("Unresolved syllable spelling (stress omitted): " + ", ".join(sorted(set(skipped))), file=sys.stderr)


if __name__ == "__main__":
    main()

