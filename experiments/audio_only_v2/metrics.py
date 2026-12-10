"""One-to-one temporal matching and explicit missing-support semantics."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def prf(tp, fp, fn):
    return dict(precision=float(tp/(tp+fp)) if tp+fp else None,
                recall=float(tp/(tp+fn)) if tp+fn else None,
                f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None)


def classification_from_cm(cm, labels, target_labels=None):
    cm = np.asarray(cm, dtype=float)
    per_class = {}
    for i, label in enumerate(labels):
        tp, support = cm[i, i], cm[i].sum()
        stats = prf(tp, cm[:, i].sum()-tp, support-tp)
        if not support:
            stats['f1'] = None
        per_class[label] = dict(**stats, support=float(support))
    included = [per_class[c] for c in (target_labels or labels) if per_class[c]['support'] > 0]
    return dict(accuracy=float(np.trace(cm)/cm.sum()) if cm.sum() else None,
                balanced_accuracy=float(np.mean([x['recall'] for x in included])) if included else None,
                macro_f1=float(np.mean([x['f1'] for x in included])) if included else None,
                per_class=per_class, confusion_matrix=cm.tolist(), labels=labels,
                predicted_distribution=dict(zip(labels, cm.sum(0).tolist())),
                macro_definition='mean over target classes with positive reference support')


def classification(gold, predicted, labels, target_labels=None):
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(gold, predicted):
        if a >= 0:
            cm[int(a), int(b)] += 1
    return classification_from_cm(cm, labels, target_labels)


def match(gold, predicted, tolerance):
    if not gold or not predicted:
        return []
    distance = np.abs(np.array([e['time'] for e in gold])[:, None] - np.array([e['time'] for e in predicted])[None, :])
    # Same time-only Hungarian matching as v1. The penalty makes cardinality
    # lexicographically more important than distance; labels never affect pairs.
    penalty = (min(distance.shape)+1)*(tolerance+1)
    a, b = linear_sum_assignment(np.where(distance <= tolerance+1e-9, distance, penalty))
    return [(int(i), int(j)) for i, j in zip(a, b) if distance[i, j] <= tolerance+1e-9]


def event_counts(gold, predicted, tolerance=.1):
    pairs = match(gold, predicted, tolerance)
    gi, pi = {a for a, _ in pairs}, {b for _, b in pairs}
    table = {c: [0, 0, 0, sum(e['label'] == c for e in gold)] for c in ('S', 'F')}
    cm = np.zeros((3, 3), dtype=int)  # S,F,miss
    errors = []
    all_pairs = [(gold[a], predicted[b]) for a, b in pairs]
    all_pairs += [(g, None) for a, g in enumerate(gold) if a not in gi]
    all_pairs += [(None, p) for b, p in enumerate(predicted) if b not in pi]
    for g, p in all_pairs:
        a, b = g['label'] if g else 'miss', p['label'] if p else 'miss'
        cm[['S', 'F', 'miss'].index(a), ['S', 'F', 'miss'].index(b)] += 1
        if g and p and a == b:
            table[a][0] += 1
        else:
            if g:
                table[a][2] += 1
            if p:
                table[b][1] += 1
            errors.append(dict(gold=g, predicted=p))
    distances = [abs(gold[a]['time']-predicted[b]['time']) for a, b in pairs]
    return dict(table=table, detection=[len(pairs), len(predicted)-len(pairs), len(gold)-len(pairs)],
                confusion_matrix=cm.tolist(), localization_errors=distances, errors=errors)


def aggregate_event(items):
    classes = {}
    for c in ('S', 'F'):
        values = np.sum([r['table'][c] for r in items], axis=0) if items else np.zeros(4)
        tp, fp, fn, support = values
        stats = prf(tp, fp, fn)
        if not support:
            stats['f1'] = None
        classes[c] = dict(**stats, support=float(support), tp=float(tp), fp=float(fp), fn=float(fn))
    micro = [sum(v[key] for v in classes.values()) for key in ('tp', 'fp', 'fn')]
    detection = np.sum([r['detection'] for r in items], axis=0) if items else np.zeros(3)
    local = [e for r in items for e in r.get('localization_errors', [])]
    supported = [v['f1'] for v in classes.values() if v['support']]
    return dict(macro_f1=float(np.mean(supported)) if supported else None,
                micro=prf(*micro), detection=prf(*detection), per_class=classes,
                confusion_matrix=np.sum([r['confusion_matrix'] for r in items], axis=0).tolist() if items else np.zeros((3, 3)).tolist(),
                confusion_labels=['S', 'F', 'miss'], localization_mae=float(np.mean(local)) if local else None,
                localization_median=float(np.median(local)) if local else None, matched=len(local))


def aggregate_oracle(items):
    cm = np.sum([r['confusion_matrix'] for r in items], axis=0) if items else np.zeros((2, 2))
    return classification_from_cm(cm, ['S', 'F'])


def paired_bootstrap(left, right, mode, repetitions=1000, seed=17, groups=None):
    """Inputs: recording ID -> counts already averaged over identical seed sets."""
    if set(left) != set(right) or not left:
        raise ValueError('Paired comparison needs exactly the same nonempty record set')
    ids = sorted(left)
    group_map = groups or {n: n for n in ids}
    units = sorted(set(group_map[n] for n in ids))
    members = {g: [n for n in ids if group_map[n] == g] for g in units}
    summarize = aggregate_oracle if mode == 'oracle' else aggregate_event
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        sample = [n for g in rng.choice(units, len(units), replace=True) for n in members[g]]
        a, b = summarize([left[n] for n in sample])['macro_f1'], summarize([right[n] for n in sample])['macro_f1']
        if a is not None and b is not None:
            differences.append(a-b)
    if not differences:
        return dict(ci95=None, valid_replicates=0)
    delta = summarize(list(left.values()))['macro_f1']-summarize(list(right.values()))['macro_f1']
    return dict(difference=delta, ci95=np.quantile(differences, [.025, .975]).tolist(),
                valid_replicates=len(differences), sampling_unit='source recording group',
                multiplicity_adjusted=False)
