"""Score the frozen classifiers and printed marks against the blind listening review."""
import argparse
import csv
import hashlib

import numpy as np

from acoustics import ROOT
from annotate import probability
from evaluate_new_pauses import load_json
from experiment import OUT, TEST, event_scores, save


def run(internal=False):
    manifest_name = "internal_pause_review_items.json" if internal else "pause_review_blind_items.json"
    answer_name = "internal_pause_blind_review.csv" if internal else "pause_blind_review.csv"
    output_name = "internal_pause_blind_evaluation.json" if internal else "pause_blind_evaluation.json"
    manifest = load_json(OUT / manifest_name)
    with (ROOT / "data" / answer_name).open(encoding="utf-8-sig", newline="") as stream:
        answers = list(csv.DictReader(stream))
    boundaries = {}
    for path in sorted((OUT / "pause_holdout_alignments").glob("*.json")):
        r = load_json(path)
        if r["id"] not in TEST:
            raise ValueError(f"Unexpected recording in holdout: {path.name}")
        for left, right in zip(r["words"], r["words"][1:]):
            if left["pause_label"] is not None:
                key = (r["id"], left["text"], left["end"], right["text"], right["start"])
                if key in boundaries:
                    raise ValueError(f"Duplicate boundary: {key}")
                boundaries[key] = left
    models, fingerprints = {}, {}
    for name in ("model", "model_pause_candidate", "model_pause_reviewed"):
        path = OUT / f"{name}.json"
        models[name] = load_json(path)["pause"]
        fingerprints[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    items = []
    for expected, answer in zip(manifest, answers, strict=True):
        key = (int(answer["record_id"]), answer["left"], float(answer["left_end_s"]),
               answer["right"], float(answer["right_start_s"]))
        expected_key = tuple(expected[k] for k in ("record_id", "left", "left_end_s", "right", "right_start_s"))
        if key != expected_key or int(answer["item"]) != expected["item"]:
            raise ValueError(f"Blind review order or boundary changed: {answer}")
        word = boundaries.pop(key)
        heard = {"0": 0, "1": 1, "unsure": None}[answer["heard_pause"]]
        predictions = {name: int(probability(model, word["boundary"]) >= model.get("threshold", .5))
                       for name, model in models.items()}
        items.append(dict(**expected, heard_pause=heard, printed_mark=word["pause_label"], **predictions))
    scored = [item for item in items if item["heard_pause"] is not None]
    labels = np.array([item["heard_pause"] for item in scored])
    results = {}
    for name in ("printed_mark", *models):
        pred = np.array([item[name] for item in scored])
        results[name] = dict(**event_scores(labels, pred), true_negative=int(((labels == 0) & (pred == 0)).sum()))
    report = dict(scored=len(scored), unsure=len(items)-len(scored),
                  model_sha256=fingerprints, scores=results, items=items)
    if internal:
        design = load_json(OUT / "internal_pause_evaluation.json")
        for name, fingerprint in fingerprints.items():
            if design["scores_against_printed_marks"][name]["sha256"] != fingerprint:
                raise ValueError(f"Model changed since the internal listening sample was drawn: {name}")
        report["sampling"] = "Unweighted counts on the stratified listening sample"
        strata = []
        for stratum in design["strata"]:
            group = []
            for item in items:
                gap_ms = round(1000 * (item["right_start_s"] - item["left_end_s"]))
                band = "zero" if gap_ms == 0 else "up_to_250ms" if gap_ms <= 250 else "over_250ms"
                if (item["printed_mark"], band) == (stratum["printed"], stratum["gap_band"]):
                    group.append(item["heard_pause"])
            if len(group) != stratum["sampled"]:
                raise ValueError(f"Unexpected sample count for {stratum}")
            strata.append(dict(**stratum, heard=group.count(1), absent=group.count(0), unsure=group.count(None)))
        report["strata"] = strata
    save(output_name, report)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal", action="store_true", help="Score the within-sentence listening sample")
    run(parser.parse_args().internal)
