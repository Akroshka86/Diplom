"""Score two saved classifiers on later passages of the nine held-out recordings."""
import hashlib
import json

import numpy as np

from annotate import probability
from experiment import OUT, TEST, additional_pause_records, event_scores, rows, save


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run():
    initial = [load_json(OUT/f"alignments/{n}.json") for n in sorted(TEST)]
    models, fingerprints = {}, {}
    for name in ("model", "model_pause_candidate"):
        path = OUT/f"{name}.json"
        models[name] = load_json(path)["pause"]
        fingerprints[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    passages = additional_pause_records(initial, "pause_holdout.txt", "pause_holdout_alignments")
    if {r["id"] for r in passages} != TEST:
        raise ValueError("Missing held-out recording")

    def score(subset):
        examples = rows(subset, "pause")
        y = np.array([label for _, label in examples])
        report = {"boundaries": len(y), "marked": int(y.sum())}
        for name, model in models.items():
            pred = np.array([probability(model, b) >= model.get("threshold", .5) for b, _ in examples])
            report[name] = event_scores(y, pred)
        return report

    summary = score(passages)
    by_recording = {n: score([r for r in passages if r["id"] == n]) for n in sorted(TEST)}
    save("pause_holdout_evaluation.json", dict(model_sha256=fingerprints, recording_ids=sorted(TEST),
                                               words=sum(len(r["words"]) for r in passages),
                                               new_passages=summary, by_recording=by_recording))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
