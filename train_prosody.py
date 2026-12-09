"""Fit phonetic mark families, register and pause degrees on distinct training recordings."""
import json
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acoustics import PAUSE_CONTEXT_FEATURES
from annotate import probability
from build_rich_examples import DEST
from experiment import OUT, TEST, save
from prosody_marks import FEATURES, MARKS, REGISTERED, REGISTER_FEATURES, choose, register_row, syllable_mark


def family(code):
    return code[0] if code in REGISTERED else code


def fit(rows, fields, label, strength=.5, c=1.):
    inputs = [r["features"] for r in rows]
    if fields == REGISTER_FEATURES:
        inputs = [register_row(x, family(r["target"])) for r,x in zip(rows,inputs,strict=True)]
    x = [[row[f] for f in fields] for row in inputs]
    y = [label(r["target"]) for r in rows]
    counts = Counter(y)
    weights = {label: (len(y)/(len(counts)*n))**strength for label,n in counts.items()}
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c,max_iter=1000, class_weight=weights)).fit(x, y)
    scale, clf = pipe.steps[0][1], pipe.steps[1][1]
    return dict(features=fields, classes=clf.classes_.tolist(), mean=scale.mean_.tolist(),
                scale=scale.scale_.tolist(), coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist())


def fit_marks(rows, strength, c):
    return dict(presence=fit(rows, FEATURES, lambda s:"none" if s=="none" else "marked", strength,c),
                syllable=fit([r for r in rows if r["target"]!="none"], FEATURES, family,strength,c),
                register=fit([r for r in rows if r["target"] in REGISTERED], REGISTER_FEATURES,
                             lambda s:s[1],strength,c))


def select_marks(rows):
    groups = [r["record"] for r in rows]
    folds = list(GroupKFold(5).split(rows, groups=groups))
    gold = [r["target"] for r in rows]
    labels = sorted(set(gold)-{"none"})
    validation = []
    for strength in (0., .5, 1.):
        for c in (.25, 1.):
            pred = ["none"] * len(rows)
            for train, validate in folds:
                heads = fit_marks([rows[i] for i in train],strength,c)
                for i in validate:
                    pred[i] = syllable_mark(heads,rows[i]["features"])
            validation.append(dict(weight_exponent=strength, C=c,
                                   f1=float(f1_score(gold,pred,labels=labels,average="micro",zero_division=0))))
    best = max(validation,key=lambda v:v["f1"])
    return fit_marks(rows,best["weight_exponent"],best["C"]), validation, best


def scores(gold, pred):
    marked = sorted((set(gold) | set(pred)) - {"none"})
    return dict(rows=len(gold), counts=dict(Counter(gold)), predicted=dict(Counter(pred)),
                exact_accuracy=float(np.mean(np.array(gold) == pred)),
                marked_micro_f1=float(f1_score(gold,pred,labels=marked,average="micro",zero_division=0)),
                per_class=classification_report(gold,pred,output_dict=True,zero_division=0))


def main():
    rows = [json.loads(l) for l in DEST.read_text(encoding="utf-8").splitlines()]
    train = [r for r in rows if r["record"] not in TEST]
    test = [r for r in rows if r["record"] in TEST]
    syllables = [r for r in train if r["task"] == "syllable"]
    pauses = [r for r in train if r["task"] == "pause" and r["target"] in ("P1","P2","P3")]
    rich, validation, selected = select_marks(syllables)
    rich["pause_degree"] = fit(pauses, PAUSE_CONTEXT_FEATURES, lambda c:c)
    # Keep the existing pause detector trained on the larger, listener-reviewed training set.
    model = json.loads((OUT/"model_corpus_v1.json").read_text(encoding="utf-8"))
    model["rich"] = rich
    evaluated = [r for r in test if r["task"]=="syllable"]
    gold = [r["target"] for r in evaluated]
    pred = [syllable_mark(rich,r["features"]) for r in evaluated]
    report = dict(train_records=sorted({r["record"] for r in train}), test_records=sorted({r["record"] for r in test}),
                  training_group_cv=validation, selected=selected,
                  train_marks=dict(Counter(r["target"] for r in syllables)), train_pause_degrees=dict(Counter(r["target"] for r in pauses)),
                  syllable_exact=scores(gold,pred), syllable_family=scores(list(map(family,gold)),list(map(family,pred))))
    break_rows = [r for r in test if r["task"]=="pause" and r["target"] is not None]
    gate = model["pause"]
    predicted = [choose(rich["pause_degree"], r["features"]) if probability(gate,r["features"])>=gate["threshold"]
                 else "none" for r in break_rows]
    known = [(r["target"],p) for r,p in zip(break_rows,predicted,strict=True) if r["target"]!="ungraded"]
    report["pause_exact"] = scores([g for g,_ in known], [p for _,p in known])
    report["pause_detection"] = scores(["none" if r["target"]=="none" else "pause" for r in break_rows],
                                      ["none" if p=="none" else "pause" for p in predicted])
    report["symbols_without_training_examples"] = sorted(set(MARKS)-set(report["train_marks"])-set(report["train_pause_degrees"]))
    save("model_prosody.json",model)
    save("evaluation_prosody.json",report)
    print("Recordings:",report["train_records"],report["test_records"])
    for key in ("syllable_exact","syllable_family","pause_exact","pause_detection"):
        print(key,report[key]["rows"],report[key]["marked_micro_f1"])


if __name__ == "__main__":
    main()
