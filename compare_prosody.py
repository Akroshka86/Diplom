"""Select a prosodic annotator on grouped training folds and evaluate frozen models."""
from collections import Counter
import hashlib
import json

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from build_rich_examples import DEST
from experiment import OUT, TEST, save
from prosody_classifier import FIELDS, components, decode_scores, matrix, predict_marks
from train_prosody import scores

THRESHOLDS = (.15, .25, .35, .45, .5, .6)
MODEL = OUT / "model_comparison.joblib"


def candidates():
    forests = dict(n_estimators=100, random_state=42, n_jobs=2)
    return {
        "logistic": [LogisticRegression(C=c, max_iter=1000) for c in (.25, 2.)],
        "svm_rbf": [SVC(C=c, kernel="rbf") for c in (1., 4.)],
        "knn": [KNeighborsClassifier(n_neighbors=k, weights="distance") for k in (7, 17)],
        "random_forest": [RandomForestClassifier(min_samples_leaf=n, **forests) for n in (2, 5)],
        "extra_trees": [ExtraTreesClassifier(min_samples_leaf=n, **forests) for n in (2, 5)],
        "gradient_boosting": [HistGradientBoostingClassifier(
            max_iter=60, max_leaf_nodes=n, l2_regularization=1., early_stopping=False, random_state=42
        ) for n in (7, 15)],
    }


def fit_head(estimator, x, y):
    pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), estimator)
    known_kind = (y != "none") & (y != "ungraded")
    return {"presence": clone(pipeline).fit(x, y != "none"),
            "kind": clone(pipeline).fit(x[known_kind], y[known_kind])}


def exact_f1(y, predicted):
    labels = sorted((set(y) | set(predicted)) - {"none"})
    return float(f1_score(y, predicted, labels=labels, average="micro", zero_division=0))


def training_arrays(task, rows):
    usable = [r for r in rows if r["task"] == task and r["target"] is not None]
    features = [r["features"] for r in usable]
    return (matrix(task, features), np.array([r["target"] for r in usable]),
            np.array([r["record"] for r in usable]),
            np.array([r.get("descending_steps", False) for r in features]))


def select_task(estimates, arrays, folds):
    x, y, groups, descending = arrays
    known = y != "ungraded"
    trials = []
    for estimator in estimates:
        strength = np.full(len(y), np.nan)
        kind = np.full(len(y), "", dtype=object)
        for held in folds:
            mask = np.isin(groups, held)
            head = fit_head(estimator, x[~mask], y[~mask])
            strength[mask], kind[mask] = components(head, x[mask])
        if not np.isfinite(strength).all():
            raise ValueError("Missing validation predictions")
        for threshold in THRESHOLDS:
            predicted = decode_scores(strength, kind, threshold, descending)
            trials.append(dict(estimator=repr(estimator), threshold=threshold,
                               f1=exact_f1(y[known], predicted[known])))
    best = max(trials, key=lambda t: t["f1"])
    estimator = next(e for e in estimates if repr(e) == best["estimator"])
    head = fit_head(estimator, x, y)
    head["threshold"] = best["threshold"]
    return head, {"selected": best, "trials": trials}


def evaluate(model, rows):
    result = {}
    for task in FIELDS:
        sample = [r for r in rows if r["task"] == task and r["target"] is not None]
        y = np.array([r["target"] for r in sample])
        if "classifier" in model["tasks"][task]:
            sample = sorted(sample, key=lambda r: (r["record"], r["passage"], r["word"], r["char"]))
            from itertools import groupby
            pred = np.array([label for _, record in groupby(sample, key=lambda r: r["record"])
                             for label in predict_marks(model, task, [r["features"] for r in record])])
            y = np.array([r["target"] for r in sample])
        else:
            pred = np.array(predict_marks(model, task, [r["features"] for r in sample]))
        known = y != "ungraded"
        result[task] = scores(y[known].tolist(), pred[known].tolist())
        result[task + "_presence"] = scores(np.where(y == "none", "none", "event").tolist(),
                                            np.where(pred == "none", "none", "event").tolist())
    result["mean_exact_f1"] = float(np.mean([result[t]["marked_micro_f1"] for t in FIELDS]))
    return result


def main():
    rows = [json.loads(line) for line in DEST.read_text(encoding="utf-8").splitlines()]
    for task in FIELDS:
        if {r["record"] for r in rows if r["task"] == task and r["target"] is not None} != set(range(1, 47)):
            raise ValueError(f"Rebuild the 46-recording dataset before training {task}")
    train = [r for r in rows if r["record"] not in TEST]
    test = [r for r in rows if r["record"] in TEST]
    groups = np.array([r["record"] for r in train])
    folds = [sorted(set(groups[idx].tolist())) for _, idx in GroupKFold(5).split(groups, groups=groups)]
    arrays = {task: training_arrays(task, train) for task in FIELDS}
    report = dict(train_records=sorted(set(groups.tolist())), test_records=sorted(TEST),
                  validation_records=folds, features=FIELDS, sklearn=sklearn.__version__,
                  dataset_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
                  selection="Mean of pooled out-of-fold exact marked micro-F1 for syllables and pauses",
                  counts={}, models={})
    for split, data in (("train", train), ("test", test)):
        report["counts"][split] = {t: dict(Counter(str(r["target"]) for r in data if r["task"] == t)) for t in FIELDS}
    report["rows_per_recording"] = {
        n: dict(Counter(r["task"] for r in rows if r["record"] == n)) for n in range(1, 47)
    }
    trained = {}
    for name, estimates in candidates().items():
        model = dict(method=name, tasks={}, feature_names=FIELDS, sklearn=sklearn.__version__)
        cv = {}
        for task in FIELDS:
            model["tasks"][task], cv[task] = select_task(estimates, arrays[task], folds)
        cv["mean_exact_f1"] = float(np.mean([cv[t]["selected"]["f1"] for t in FIELDS]))
        report["models"][name] = {"cv": cv}
        trained[name] = model
        print(name, "training CV", round(cv["mean_exact_f1"], 4), flush=True)
    winner = max(trained, key=lambda name: report["models"][name]["cv"]["mean_exact_f1"])
    report["winner"] = winner
    for name, model in trained.items():
        report["models"][name]["test"] = evaluate(model, test)
    pending = MODEL.with_suffix(".tmp")
    joblib.dump(trained[winner], pending, compress=3)
    if evaluate(joblib.load(pending), test) != report["models"][winner]["test"]:
        raise ValueError("Saved model failed test prediction round trip")
    pending.replace(MODEL)
    save("comparison_prosody.json", report)
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
