"""Fit the corpus_v1 acoustic baselines and evaluate the frozen models by recording."""
import sqlite3
from contextlib import closing

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict

from acoustics import PAUSE_CONTEXT_FEATURES, SYLLABLE_FEATURES
from build_corpus import DEST
from experiment import TEST, classifier, event_scores, export_classifier, save


def samples(db, split, task, features):
    row_index = "nucleus_index" if task.startswith("syllables") else "right_word_id"
    examples = db.execute(f"""SELECT {', '.join(features)}, target, record_id
        FROM {split}_{task} ORDER BY record_id, segment_id, word_id, {row_index}""")
    matrix = np.asarray(examples.fetchall(), dtype=float)
    return matrix[:, :-2], matrix[:, -2].astype(int), matrix[:, -1].astype(int)


def compare(db, task, features, simple_feature, *, expanded=False):
    x, y, groups = samples(db, "train", task, features)
    test_x, test_y, test_groups = samples(db, "test", task, features)
    if set(groups) & TEST or set(test_groups) != TEST:
        raise ValueError(f"Unexpected recording split for {task}")
    folds = list(GroupKFold(5).split(x, y, groups))
    result = {"train_rows": len(y), "test_rows": len(test_y),
              "test_all_positive": event_scores(test_y, np.ones_like(test_y))}
    reference = ("baseline", simple_feature) if expanded else ("single_feature", (simple_feature,))
    for version, fields in (reference, ("full", features)):
        cols = [features.index(f) for f in fields]
        estimator = classifier()
        if expanded and version == "full":
            estimator = Pipeline([("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
                                  *estimator.steps])
        probs = cross_val_predict(estimator, x[:, cols], y, cv=folds, method="predict_proba")[:, 1]
        # Compare the same prespecified thresholds for both feature sets using training recordings only.
        thresholds = (.35, .45, .5, .55, .65, .75)
        grid = {t: event_scores(y, probs >= t) for t in thresholds}
        threshold = max(thresholds, key=lambda t: (grid[t]["f1"], grid[t]["precision"], -abs(t-.5)))
        fit = estimator.fit(x[:, cols], y)
        test_probs = fit.predict_proba(test_x[:, cols])[:, 1]
        result[version] = dict(features=fields, threshold=threshold, train_oof_by_threshold=grid,
                               test=event_scores(test_y, test_probs >= threshold),
                               test_at_half=event_scores(test_y, test_probs >= .5))
        if version == "full":
            if expanded:
                model = export_classifier(fit[1:], fields, threshold)
                model["fill"] = fit.named_steps["fill"].statistics_.tolist()
            else:
                model = export_classifier(fit, fields, threshold)
    return model, result


def main():
    model, report = {}, {}
    with closing(sqlite3.connect(DEST.as_uri() + "?mode=ro", uri=True)) as db:
        for task, key, fields, simple in (
            ("syllables", "stress", SYLLABLE_FEATURES, "duration"),
            ("boundaries", "pause", PAUSE_CONTEXT_FEATURES, "gap"),
        ):
            model[key], report[key] = compare(db, task, fields, simple)
            for version in ("single_feature", "full"):
                result = report[key][version]
                print(key, version, result["threshold"], result["test"])
    save("model_corpus_v1.json", model)
    save("baseline_corpus_v1.json", report)


if __name__ == "__main__":
    main()
