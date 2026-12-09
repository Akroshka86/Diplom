"""Decode syllable signs with transitions learned from training transcripts."""
import numpy as np
from threadpoolctl import threadpool_limits

from prosody_classifier import matrix


def relation(left, right):
    a, b = left["_word_id"], right["_word_id"]
    if b == a:
        return 0
    if b != a+1 or right["sentence_left"] == 0:
        return -1
    return 1 if right["phrase_left"] else 2


def transition_scores(classes, sequences):
    index = {v: i for i,v in enumerate(classes)}
    counts = np.zeros((3, len(classes), len(classes)))
    for rows in sequences:
        for left, right in zip(rows, rows[1:]):
            rel = relation(left["features"], right["features"])
            if rel >= 0:
                counts[rel,index[left["target"]],index[right["target"]]] += 1
    marginal = counts.sum(axis=1, keepdims=True) + 1
    marginal /= marginal.sum(axis=2, keepdims=True)
    smoothed = counts + 12*marginal
    return np.log(smoothed / smoothed.sum(axis=2,keepdims=True) / marginal)


def decode(log_probs, rows, classes, transitions, weight, none_scale):
    emissions = log_probs.copy()
    emissions[:,list(classes).index("none")] += np.log(none_scale)
    best = emissions.copy()
    previous = np.zeros(best.shape, dtype=int)
    cuts = [0]
    for i in range(1,len(rows)):
        rel = relation(rows[i-1], rows[i])
        if rel < 0:
            cuts.append(i)
            continue
        scores = best[i-1,:,None] + weight*transitions[rel]
        previous[i] = scores.argmax(axis=0)
        best[i] += scores.max(axis=0)
    cuts.append(len(rows))
    path = np.empty(len(rows), dtype=int)
    for start, end in zip(cuts, cuts[1:]):
        path[end-1] = best[end-1].argmax()
        for i in range(end-1,start,-1):
            path[i-1] = previous[i,path[i]]
    out = classes[path].tolist()
    for i, row in enumerate(rows):
        if out[i] == "S" and row.get("descending_steps"):
            out[i] = "DESC"
    return out


def predict_sequence(model, rows):
    head = model["tasks"]["syllable"]
    clf = head["classifier"]
    with threadpool_limits(limits=2):
        probs = clf.predict_proba(matrix("syllable", rows, model["feature_names"]["syllable"]))
    return decode(np.log(np.maximum(probs,1e-8)), rows, clf.classes_, head["transitions"],
                  head["weight"], head["none_scale"])
