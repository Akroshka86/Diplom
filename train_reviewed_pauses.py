"""Fit the existing candidate with listener decisions substituted on reviewed training boundaries."""
import csv
from html import escape
from random import Random
from urllib.parse import quote

import numpy as np

from acoustics import ROOT
from annotate import probability
from evaluate_new_pauses import load_json
from experiment import OUT, TEST, arrays, classifier, event_scores, export_classifier, rows, save


def load_records(directory):
    return [load_json(path) for path in sorted(directory.glob("*.json"))]


def apply_listening_review(records):
    boundaries = {}
    for r in records:
        for left, right in zip(r["words"], r["words"][1:]):
            if left["pause_label"] is None:
                continue
            key = (r["id"], f'{left["end"]:.2f}', left["text"], right["text"])
            if key in boundaries:
                raise ValueError(f"Ambiguous boundary: {key}")
            boundaries[key] = left
    with (ROOT / "data/pause_listening_review.csv").open(encoding="utf-8-sig", newline="") as stream:
        decisions = list(csv.DictReader(stream))
    changed = 0
    for d in decisions:
        key = (int(d["record_id"]), d["left_end_s"], d["left"], d["right"])
        word = boundaries.pop(key, None)
        if word is None or word["pause_label"] != int(d["page_pause"]) or d["heard_pause"] not in {"0", "1"}:
            raise ValueError(f"Invalid or stale review entry: {key}")
        heard = int(d["heard_pause"])
        changed += word["pause_label"] != heard
        word["pause_label"] = heard
    return len(decisions), changed


def export_blind_review(records):
    rng = Random(20261202)
    sample = []
    for n in sorted(TEST):
        pairs = [(r, left, right) for r in records if r["id"] == n
                 for left, right in zip(r["words"], r["words"][1:]) if left["pause_label"] is not None]
        sample.extend(rng.sample(pairs, 2))
    rng.shuffle(sample)
    items, manifest = [], []
    for i, (r, left, right) in enumerate(sample, 1):
        start, end = max(0.,left["start"]-.4), right["end"]+.4
        words = escape(left["text"] + " / " + right["text"])
        items.append(f'<li><b lang="en">{words}</b><audio controls preload="none" '
                     f'src="../Dataset/Dataset/{quote(r["audio"])}#t={start:.2f},{end:.2f}"></audio></li>')
        manifest.append(dict(item=i, record_id=r["id"], left=left["text"], right=right["text"],
                             left_end_s=left["end"], right_start_s=right["start"]))
    page = ('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Паузы на слух</title>'
            '<style>body{font:18px/1.5 system-ui;max-width:42rem;margin:2rem auto;padding:0 1rem}'
            'audio{display:block;width:100%;margin:.3rem 0 1rem}</style><h1>Паузы на слух</h1>'
            '<p>Для каждого номера оцените стык между словами по обе стороны от черты. '
            'Варианты ответа: «есть», «нет», «не уверен». Смех или очень короткую паузу можно отметить отдельно.</p>'
            '<ol>' + ''.join(items) + '</ol></html>')
    (OUT/"pause_review_blind.html").write_text(page, encoding="utf-8")
    save("pause_review_blind_items.json", manifest)


def run():
    initial = load_records(OUT / "alignments")
    extra = load_records(OUT / "pause_alignments")
    if any(r["id"] in TEST for r in extra):
        raise ValueError("Held-out record in training supplements")
    train = [r for r in initial if r["id"] not in TEST] + extra
    original_model = load_json(OUT / "model_pause_candidate.json")
    old = original_model["pause"]
    reviewed, changed = apply_listening_review(train)
    x, y = arrays(train, "pause", old["features"])
    updated = export_classifier(classifier().fit(x, y), old["features"], old["threshold"])
    later = load_records(OUT / "pause_holdout_alignments")
    if {r["id"] for r in later} != TEST:
        raise ValueError("Unexpected recordings in held-out passages")
    export_blind_review(later)
    report = dict(reviewed=reviewed, changed=changed, training_boundaries=len(y), training_positive=int(y.sum()))
    for name, records in (("initial", [r for r in initial if r["id"] in TEST]), ("later", later)):
        examples = rows(records, "pause")
        labels = np.array([label for _, label in examples])
        report[name] = {"boundaries": len(labels)}
        for version, model in (("before", old), ("after", updated)):
            predicted = np.array([probability(model, b) >= model["threshold"] for b, _ in examples])
            report[name][version] = event_scores(labels, predicted)
    save("model_pause_reviewed.json", dict(original_model, pause=updated))
    save("pause_listening_evaluation.json", report)
    print(report)


if __name__ == "__main__":
    run()
