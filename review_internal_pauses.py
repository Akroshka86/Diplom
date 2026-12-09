"""Score and sample previously unheard word boundaries inside sentences."""
import base64
import hashlib
import io
import json
import re
from collections import defaultdict
from html import escape
from random import Random

import numpy as np
import soundfile as sf

from acoustics import ROOT, RATE, read_audio
from annotate import probability
from evaluate_new_pauses import load_json
from experiment import OUT, TEST, event_scores, save


def collect():
    previous = {(i["record_id"], i["left_end_s"], i["right_start_s"])
                for i in load_json(OUT/"pause_review_blind_items.json")}
    cases = []
    seen = set()
    for path in sorted((OUT/"pause_holdout_alignments").glob("*.json")):
        rec = load_json(path)
        if rec["id"] not in TEST:
            raise ValueError(f"Unexpected recording {path.name}")
        for left, right in zip(rec["words"], rec["words"][1:]):
            if left["pause_label"] is None:
                continue
            separator = rec["text"][left["offset"]+len(left["text"]):right["offset"]]
            key = rec["id"], left["end"], right["start"]
            if key in previous or re.search(r"[.!?…\n\r]", separator):
                continue
            if key in seen:
                raise ValueError(f"Duplicate word boundary {key}")
            seen.add(key)
            gap = round(right["start"]-left["end"], 4)
            if gap < 0:
                raise ValueError(f"Overlapping words at {key}")
            band = "zero" if gap == 0 else "up_to_250ms" if gap <= .25 else "over_250ms"
            cases.append(dict(record_id=rec["id"], audio=rec["audio"], left=left["text"], right=right["text"],
                              left_end_s=left["end"], right_start_s=right["start"], gap_band=band,
                              clip_start=max(0.,left["start"]-.4), clip_end=right["end"]+.4,
                              printed=left["pause_label"], features=left["boundary"]))
    return cases


def score(cases):
    truth = np.array([c["printed"] for c in cases])
    results = {}
    for name in ("model", "model_pause_candidate", "model_pause_reviewed"):
        path = OUT/f"{name}.json"
        model = load_json(path)["pause"]
        pred = np.array([probability(model,c["features"]) >= model.get("threshold",.5) for c in cases])
        results[name] = dict(**event_scores(truth,pred), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return results


def export_page(sample):
    manifest = []
    cards = []
    signals = {}
    for i, c in enumerate(sample, 1):
        if c["audio"] not in signals:
            signals[c["audio"]] = read_audio(ROOT/"Dataset/Dataset"/c["audio"])
        clip = signals[c["audio"]][round(c["clip_start"]*RATE):round(c["clip_end"]*RATE)]
        if not len(clip):
            raise ValueError(f"Empty clip {i}")
        buffer = io.BytesIO()
        sf.write(buffer, clip, RATE, format="WAV", subtype="PCM_16")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        manifest.append(dict(item=i, **{k:c[k] for k in ("record_id","left","right","left_end_s","right_start_s")}))
        answers = "".join(f'<label><input type="radio" name="i{i}" value="{v}">{v}</label>'
                          for v in ("Есть", "Нет", "Не уверен"))
        cards.append(f'<fieldset><legend>{i}. <span lang="en">{escape(c["left"])} / {escape(c["right"])}</span>'
                     f'</legend><audio controls preload="none" src="data:audio/wav;base64,{encoded}"></audio>'
                     f'<div>{answers}</div></fieldset>')
    key = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    page = (ROOT/"tools/internal_pause_form.html").read_text(encoding="utf-8")
    (OUT/"internal_pause_review.html").write_text(page.replace("<!--CASES-->","".join(cards)).replace("MANIFEST_KEY",key),
                                                   encoding="utf-8")
    save("internal_pause_review_items.json", manifest)


def run():
    cases = collect()
    strata = defaultdict(list)
    for c in cases:
        strata[c["printed"], c["gap_band"]].append(c)
    rng = Random(20261203)
    sample = []
    counts = []
    for label in (0,1):
        for band in ("zero", "up_to_250ms", "over_250ms"):
            group = strata[label,band]
            sample.extend(rng.sample(group,3))
            counts.append(dict(printed=label, gap_band=band, eligible=len(group), sampled=3))
    rng.shuffle(sample)
    export_page(sample)
    report = dict(eligible=len(cases), printed=sum(c["printed"] for c in cases), strata=counts,
                  scores_against_printed_marks=score(cases))
    save("internal_pause_evaluation.json", report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    run()
