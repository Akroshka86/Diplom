"""Paired, recording-held-out comparison of F0 references on the training dialogues."""
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from acoustics import ROOT, RATE, SYLLABLE_FEATURES, pitch_track, read_audio
from build_corpus import DEST
from experiment import classifier, event_scores, save


MIN_REFERENCE_NUCLEI = 5
VARIANTS = ("fragment", "recording_range", "role_range")


def collect(db):
    rows = []
    # Recreate the frame grid used at extraction. The existing pitch is a median
    # in semitones relative to the segment, so adding its origin restores absolute pitch.
    recordings = db.execute("""SELECT record_id,audio FROM recordings WHERE split='train'
        AND record_id IN (SELECT record_id FROM train_word_speakers) ORDER BY record_id""")
    for rec, path in recordings:
        signal = read_audio(ROOT / path)
        segments = db.execute("SELECT segment_id,start_s,end_s FROM segments WHERE record_id=? ORDER BY start_s",
                              (rec,))
        for segment, start, end in segments:
            lo, hi = max(0, round((start-.04)*RATE)), min(len(signal), round((end+.04)*RATE))
            times, f0, _ = pitch_track(signal[lo:hi])
            times += lo / RATE
            voiced = f0[np.isfinite(f0)]
            center = 12*np.log2(np.median(voiced)) if len(voiced) else None
            nuclei = db.execute("""SELECT s.*, w.record_id, w.role_id FROM syllables s
                JOIN train_word_speakers w USING(word_id)
                WHERE w.segment_id=? AND w.status='page' AND w.issues='[]'
                ORDER BY w.word_index,s.nucleus_index""", (segment,))
            for row in nuclei:
                r = dict(row)
                if r["voicing"] > 0:
                    frames = (times >= r["start_s"]) & (times < r["end_s"])
                    if not frames.any():
                        frames[np.argmin(abs(times - (r["start_s"] + r["end_s"])/2))] = True
                    values = f0[frames & np.isfinite(f0)]
                    restored = r["pitch"] + center
                    if not len(values) or not np.isclose(restored, np.median(12*np.log2(values)), atol=.01):
                        raise ValueError(f"F0 grid differs from corpus at {r['word_id']}")
                    r["absolute_pitch"] = restored
                rows.append(r)
    return rows


def matrices(rows):
    by_record, by_role = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["voicing"] >= .5:
            obs = (r["word_id"], r["absolute_pitch"])
            by_record[r["record_id"]].append(obs)
            by_role[r["role_id"]].append(obs)
    x = {name: [] for name in VARIANTS}
    targets, groups, roles = [], [], set()
    skipped = Counter()
    for r in rows:
        if r["target"] is None:
            continue
        if not r["voicing"]:
            skipped["no_voiced_frames"] += 1
            continue
        profiles = []
        for ref in (by_record[r["record_id"]], by_role[r["role_id"]]):
            others = [p for word, p in ref if word != r["word_id"]]
            if len(others) < MIN_REFERENCE_NUCLEI:
                break
            q10, med, q90 = np.percentile(others, [10, 50, 90])
            if q90-q10 < 1:
                break
            profiles.append((med, q90-q10))
        if len(profiles) != 2:
            skipped["insufficient_reference"] += 1
            continue
        for name, profile in zip(VARIANTS, [None, *profiles], strict=True):
            features = dict(r)
            if profile:
                mid, width = profile
                features["pitch"] = (r["absolute_pitch"] - mid) / width
                for fld in ("range", "slope"):
                    features[fld] /= width
            x[name].append([features[f] for f in SYLLABLE_FEATURES])
        targets.append(r["target"])
        groups.append(r["record_id"])
        roles.add(r["role_id"])
    return x, np.array(targets), np.array(groups), sorted(roles), skipped


def paired_interval(y, base, candidate, groups):
    # Resample entire recordings. This interval conditions on the fitted OOF predictions.
    def counts(pred, mask):
        hits = np.sum(pred[mask] & (y[mask] == 1))
        return [2*hits, np.sum(pred[mask]) + np.sum(y[mask])]
    table = np.array([[counts(p, groups == g) for p in (base, candidate)] for g in np.unique(groups)])
    rng = np.random.default_rng(42)
    sampled = table[rng.integers(len(table), size=(5000, len(table)))].sum(axis=1)
    scores = sampled[:, :, 0]/sampled[:, :, 1]
    return np.percentile(scores[:, 1]-scores[:, 0], [2.5, 97.5]).tolist()


def describe_boundaries(db):
    rows = db.execute("""SELECT t.speaker_change,b.gap,b.quiet_time,b.relative_duration,
                CASE WHEN a.voicing>0 AND z.voicing>0 THEN abs(b.pitch_change) END AS abs_f0_change
        FROM train_speaker_boundaries t JOIN boundaries b
          ON b.word_id=t.left_word_id AND b.right_word_id=t.right_word_id
        JOIN train_word_speakers l ON l.word_id=b.word_id
        JOIN train_word_speakers r ON r.word_id=b.right_word_id
        JOIN syllables a ON a.word_id=b.word_id AND a.nucleus_index=(
            SELECT max(nucleus_index) FROM syllables WHERE word_id=b.word_id)
        JOIN syllables z ON z.word_id=b.right_word_id AND z.nucleus_index=0
        WHERE t.timing_ok=1 AND t.speaker_change IS NOT NULL AND b.gap IS NOT NULL
          AND l.status='page' AND r.status='page'""").fetchall()
    summary = {}
    for label, change in (("same_role", 0), ("changed_role", 1)):
        subset = [r for r in rows if r["speaker_change"] == change]
        summary[label] = {}
        for field in ("gap", "quiet_time", "relative_duration", "abs_f0_change"):
            values = [r[field] for r in subset if r[field] is not None]
            summary[label][field] = dict(count=len(values), median=float(np.median(values)) if values else None)
    return summary


def main():
    with closing(sqlite3.connect(DEST.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = collect(db)
        total = db.execute("SELECT count(*) FROM train_syllables").fetchone()[0]
        turns = db.execute("""SELECT count(*), count(b.target) FROM train_speaker_boundaries s
            LEFT JOIN boundaries b ON s.left_word_id=b.word_id AND s.right_word_id=b.right_word_id
            WHERE s.speaker_change=1""").fetchone()
        boundary_summary = describe_boundaries(db)
    x, y, groups, roles, skipped = matrices(rows)
    folds = list(GroupKFold(5).split(y, y, groups))
    report = dict(train_labelled_nuclei=total, individual_role_labelled=sum(r["target"] is not None for r in rows),
                  evaluated=len(y), positive=int(y.sum()), recordings=len(set(groups)), roles=len(roles),
                  exclusions_after_role_filter=dict(skipped), min_other_nuclei=MIN_REFERENCE_NUCLEI,
                  reference_min_voicing=.5, reference_min_span_semitones=1, threshold=.5,
                  speaker_changes=turns[0], changes_with_pause_target=turns[1],
                  within_segment_boundaries=boundary_summary,
                  validation_groups=[sorted(map(int, set(groups[test]))) for _, test in folds], metrics={})
    predictions = {}
    for name in VARIANTS:
        probs = cross_val_predict(classifier(), np.array(x[name]), y, groups=groups,
                                  cv=folds, method="predict_proba")[:, 1]
        predictions[name] = probs >= report["threshold"]
        report["metrics"][name] = dict(**event_scores(y, predictions[name]),
                                       average_precision=float(average_precision_score(y, probs)))
    for name in VARIANTS[:2]:
        report[f"role_minus_{name}"] = dict(
            delta_f1=report["metrics"]["role_range"]["f1"] - report["metrics"][name]["f1"],
            paired_bootstrap_95pct=paired_interval(y, predictions[name], predictions["role_range"], groups))
    save("speaker_f0_study.json", report)
    print(report)


if __name__ == "__main__":
    main()
