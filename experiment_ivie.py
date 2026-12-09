"""Paired ablation of auxiliary IViE prominence supervision for the existing forest."""
import hashlib
import json
from copy import deepcopy

import joblib
import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from build_ivie import DATA, EXAMPLES
from build_rich_examples import DEST
from compare_prosody import MODEL, evaluate, exact_f1, training_arrays
from experiment import OUT, TEST, save
from prosody_classifier import components, decode_scores, matrix, predict_marks


def augmented_gate(template, x, y, extra_x, extra_y):
    return clone(template).fit(np.vstack((x, extra_x)), np.concatenate((y != "none", extra_y)))


def grouped_validation(head, arrays, extra_x, extra_y, folds):
    x, y, groups, descending = arrays
    predicted = {name: np.full(len(y), "", dtype=object) for name in ("local", "local_ivie")}
    for held in folds:
        held = np.isin(groups, held)
        fit = ~held
        positive = fit & (y != "none")
        kind = clone(head["kind"]).fit(x[positive], y[positive])
        for name in predicted:
            if name == "local":
                gate = clone(head["presence"]).fit(x[fit], y[fit] != "none")
            else:
                gate = augmented_gate(head["presence"], x[fit], y[fit], extra_x, extra_y)
            strength, labels = components({"presence": gate, "kind": kind}, x[held])
            predicted[name][held] = decode_scores(strength, labels, head["threshold"], descending[held])
    return {name: exact_f1(y, values) for name, values in predicted.items()}


def per_record(model, test):
    counts = []
    for rec in sorted(TEST):
        sample = [r for r in test if r["record"] == rec and r["task"] == "syllable"]
        gold = np.array([r["target"] for r in sample])
        pred = np.array(predict_marks(model, "syllable", [r["features"] for r in sample]))
        counts.append([int(np.sum((gold == pred) & (gold != "none"))),
                       int(np.sum((gold != pred) & (pred != "none"))),
                       int(np.sum((gold != pred) & (gold != "none")))])
    return np.array(counts)


def pooled_f1(counts):
    tp, fp, fn = counts.T
    return 2 * tp / (2 * tp + fp + fn)


def main():
    reference = json.loads((OUT / "comparison_prosody.json").read_text(encoding="utf-8"))
    if reference["dataset_sha256"] != hashlib.sha256(DEST.read_bytes()).hexdigest():
        raise ValueError("Local experiment dataset has changed")
    local = [json.loads(line) for line in DEST.read_text(encoding="utf-8").splitlines()]
    train = [r for r in local if r["record"] not in TEST]
    test = [r for r in local if r["record"] in TEST]
    extra = [json.loads(line) for line in EXAMPLES.read_text(encoding="utf-8").splitlines()]
    extra_x = matrix("syllable", [r["features"] for r in extra])
    extra_y = np.array([r["prominent"] for r in extra])
    baseline = joblib.load(MODEL)
    if baseline["method"] != "random_forest":
        raise ValueError("Expected the reference random forest")
    arrays = training_arrays("syllable", train)
    head = baseline["tasks"]["syllable"]
    cv = grouped_validation(head, arrays, extra_x, extra_y, reference["validation_records"])
    previous = reference["models"]["random_forest"]
    if not np.isclose(cv["local"], previous["cv"]["syllable"]["selected"]["f1"]):
        raise ValueError("Original grouped validation did not reproduce")
    model = deepcopy(baseline)
    model["tasks"]["syllable"]["presence"] = augmented_gate(head["presence"], *arrays[:2], extra_x, extra_y)
    result = {name: evaluate(candidate, test) for name, candidate in
              (("local", baseline), ("local_ivie", model))}
    if result["local"] != previous["test"] or result["local"]["pause"] != result["local_ivie"]["pause"]:
        raise ValueError("Incompatible baseline or test set")
    before, after = per_record(baseline, test), per_record(model, test)
    draws = np.random.default_rng(42).integers(0, len(TEST), size=(10000, len(TEST)))
    changes = pooled_f1(after[draws].sum(axis=1)) - pooled_f1(before[draws].sum(axis=1))
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["files"]
    used = {r["recording"] for r in extra}
    report = dict(train_records=reference["train_records"], test_records=sorted(TEST),
                  local_sha256=reference["dataset_sha256"], external_sha256=hashlib.sha256(EXAMPLES.read_bytes()).hexdigest(),
                  baseline_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                  source_files=len(manifest), used_files=len(used), speakers=len({manifest[i]["speaker"] for i in used}),
                  external_nuclei=len(extra), external_prominent=int(extra_y.sum()),
                  external_seconds=sum(manifest[i]["seconds"] for i in used),
                  transfer="Pool IViE prominence with local syllable-mark presence at equal per-row weight. Freeze other heads and thresholds.",
                  validation_syllable_exact_f1=cv, test=result,
                  syllable_exact_delta_95pct_paired_recording_bootstrap=np.quantile(changes, [.025,.975]).tolist(),
                  test_counts_tp_fp_fn={n: {"local": b.tolist(), "local_ivie": a.tolist()}
                                        for n,b,a in zip(sorted(TEST),before,after,strict=True)})
    pending = OUT / "model_ivie.tmp"
    joblib.dump(model, pending, compress=3)
    if evaluate(joblib.load(pending), test) != result["local_ivie"]:
        raise ValueError("Saved model did not reproduce its scores")
    pending.replace(OUT / "model_ivie.joblib")
    save("evaluation_ivie.json", report)
    for name in result:
        print(name, "cv", cv[name], "test", {k: v["marked_micro_f1"] if isinstance(v, dict) else v
                                            for k,v in result[name].items()})
    print("Paired interval:", report["syllable_exact_delta_95pct_paired_recording_bootstrap"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
