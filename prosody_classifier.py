"""Batch inference shared by the model comparison and the text annotator."""
import numpy as np
from scipy.special import expit

from acoustics import PAUSE_CONTEXT_FEATURES
from prosody_marks import FEATURES

FIELDS = {"syllable": FEATURES, "pause": PAUSE_CONTEXT_FEATURES}


def matrix(task, rows, fields=None):
    fields = FIELDS[task] if fields is None else fields
    return np.asarray([[row[field] for field in fields] for row in rows], dtype=float)


def components(head, x):
    gate = head["presence"]
    if hasattr(gate, "decision_function"):
        strength = expit(gate.decision_function(x))
    else:
        strength = gate.predict_proba(x)[:, list(gate.classes_).index(True)]
    return strength, head["kind"].predict(x)


def decode_scores(strength, kind, threshold, descending):
    labels = np.where(strength >= threshold, kind, "none")
    return np.where((labels == "S") & descending, "DESC", labels)


def predict_marks(model, task, rows):
    if not rows:
        return []
    head = model["tasks"][task]
    if "classifier" in head:
        from sequence_prosody import predict_sequence
        return predict_sequence(model, rows)
    strength, kind = components(head, matrix(task, rows, model.get("feature_names", FIELDS)[task]))
    descending = np.asarray([row.get("descending_steps", False) for row in rows])
    return decode_scores(strength, kind, head["threshold"], descending).tolist()
