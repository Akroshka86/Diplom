"""Labels for supervision only; windows and acoustic normalization need no text."""
from collections import Counter
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from .common import ROOT, OLD, HERE, read, file_hash

IGNORE = -100
CLASSES = ['NONE', 'S', 'F']
COLUMNS = {'F1': [0, 1, 2], 'F2': [0, 1, 2, 3], 'F3': [0, 1, 2, 3, 5, 6],
           'F4': [0, 1, 2, 3, 5, 6] + list(range(7, 47))}


def load_annotations():
    """Read existing label metadata; never audio, acoustic arrays or text features."""
    original = read(OLD/'targets.json')
    negative_label = read(HERE/'configs/classes.json')['negative_source_label']
    records = {r['id']: dict(id=r['id'], duration=r['duration'], pcm_sha256=r['pcm_sha256'],
                            events=r['events'][0], none_intervals=[], reviewed_intervals=[]) for r in original}
    sources = [ROOT/'data'/name for name in ('rich_examples.jsonl', 'rich_extensions.jsonl', 'rich_recovered.jsonl')]
    rows = [row for path in sources for row in (read_line(line) for line in path.read_text(encoding='utf-8').splitlines()) if row['task'] == 'syllable']
    keys = {}
    for row in rows:
        key = (row['record'], row['passage'], row['word'], row.get('char'))
        if key in keys and keys[key] != row['target']:
            raise ValueError(f'Conflicting source labels: {key}')
        keys[key] = row['target']
    source_paths = sources + [OLD/'targets.json', HERE/'configs/classes.json', HERE/'configs/coverage_review.json', HERE/'configs/duplicate_groups.json']
    exclusions = Counter()
    for number in sorted(records):
        path = ROOT/f'.cache/improved/{number}.json'
        source_paths.append(path)
        nuclei = {(r['passage'], r['word'], r.get('char')): r for r in read(path)['rows'] if r['task'] == 'syllable'}
        for key, label in keys.items():
            if key[0] != number or label != negative_label:
                continue
            row = nuclei.get(key[1:])
            if row is None:
                exclusions['none_missing_nucleus'] += 1
                continue
            a, b = row['nucleus_start'], row['nucleus_end']
            if not (0 <= a < b <= records[number]['duration']):
                exclusions['none_invalid_nucleus'] += 1
                continue
            records[number]['none_intervals'].append([a, b])
    for entry in read(HERE/'configs/coverage_review.json')['records']:
        if entry.get('complete') is not True or not entry.get('reviewer') or not entry.get('evidence'):
            raise ValueError('Coverage extension requires complete=true, reviewer and evidence')
        rec = records[entry['record']]
        for a, b in entry['intervals']:
            if not 0 <= a < b <= rec['duration']:
                raise ValueError('Reviewed coverage outside recording')
            rec['reviewed_intervals'].append([a, b])
    return records, dict(source_hashes={str(p.relative_to(ROOT)): file_hash(p) for p in source_paths}, exclusions=dict(exclusions))


def read_line(line):
    import json
    return json.loads(line)


def mapping():
    value = read(HERE/'configs/classes.json')
    if value['classes'] != CLASSES or value['ignore_index'] != IGNORE or value['other_labels'] != 'IGNORE' or any(v not in ('S', 'F') for v in value['mapping'].values()):
        raise ValueError('S/F schema requires fixed output order NONE,S,F')
    return value['mapping']


def interval_mask(times, intervals):
    result = np.zeros(len(times), dtype=bool)
    for a, b in intervals:
        result |= (times >= a - 1e-9) & (times <= b + 1e-9)
    return result


def labels_at(record, times, class_map, radius=.04):
    """Conflicts and all other signs take precedence as IGNORE, not NONE."""
    times = np.asarray(times)
    votes = np.zeros((len(times), 3), dtype=bool)
    votes[:, 0] = interval_mask(times, record['none_intervals'] + record.get('reviewed_intervals', []))
    blocked = np.zeros(len(times), dtype=bool)
    # Reviewed continuous coverage is background except at known events. Explicit
    # none nuclei, however, cannot be silently overridden by contradictory labels.
    explicit_none = interval_mask(times, record['none_intervals'])
    for event in record['events']:
        label = class_map.get(event['label'])
        if label is None:
            a = min(event['start'], event['time'] - radius)
            b = max(event['end'], event['time'] + radius)
            blocked |= interval_mask(times, [[a, b]])
        else:
            active = np.abs(times - event['time']) <= radius + 1e-9
            votes[active, 0] = explicit_none[active]
            votes[active, CLASSES.index(label)] = True
    known = (votes.sum(1) == 1) & ~blocked & (times >= 0) & (times < record['duration'])
    labels = np.full(len(times), IGNORE, dtype=np.int64)
    labels[known] = votes[known].argmax(1)
    return labels


def gold_events(record, class_map, radius=.04):
    result = []
    for event in record['events']:
        label = class_map.get(event['label'])
        if label and labels_at(record, [event['time']], class_map, radius)[0] == CLASSES.index(label):
            result.append(dict(event, label=label, source_label=event['label']))
    return result


def group_ids(records, additional=None):
    parent = {n: n for n in records}
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    buckets = {}
    for n, r in records.items():
        buckets.setdefault(r.get('pcm_sha256', f'unique:{n}'), []).append(n)
    for group in list(buckets.values()) + (additional or []):
        if any(n not in parent for n in group):
            raise ValueError('Duplicate group references a non-source recording')
        for n in group[1:]:
            parent[find(n)] = find(group[0])
    return {n: find(n) for n in records}


def splits(records, config, additional=None):
    ids = sorted(records)
    groups = group_ids(records, additional)
    result = []
    for outer, (tr, te) in enumerate(GroupKFold(5).split(ids, groups=[groups[n] for n in ids])):
        train, test = [ids[j] for j in tr], [ids[j] for j in te]
        inner = list(GroupKFold(config['inner_folds']).split(train, groups=[groups[n] for n in train]))
        a, b = inner[config['inner_fold']]
        inner_train, validation = [train[j] for j in a], [train[j] for j in b]
        assert not ({groups[n] for n in inner_train} & {groups[n] for n in validation})
        assert not ({groups[n] for n in train} & {groups[n] for n in test})
        result.append(dict(fold=outer, train=train, test=test, inner_train=inner_train, validation=validation,
                           groups={str(n): groups[n] for n in ids}))
    return result


def half_width(context, step=.02):
    return int(round(context / step)) // 2


def window(array, center, context, step=.02):
    half = half_width(context, step)
    # Odd length; two stride-1 odd-kernel convolutions keep this center unchanged.
    positions = np.clip(center + np.arange(-half, half + 1), 0, len(array) - 1)
    return array[positions]


class Normalizer:
    def __init__(self, feature, pretrained=False):
        self.feature, self.pretrained = feature, pretrained

    def fit(self, arrays, masks):
        values = []
        for n, x in arrays.items():
            z = self.clean(x)
            values.append(z[masks[n]])
        x = np.concatenate(values)
        if not len(x):
            raise ValueError('No supervised train frames to fit normalization')
        self.mean = np.zeros(x.shape[1], dtype=np.float32)
        self.scale = np.ones(x.shape[1], dtype=np.float32)
        for j in range(x.shape[1]):
            valid = np.isfinite(x[:, j])
            if not self.pretrained and j in (0, 1):
                valid &= x[:, 2] > .5
            if not self.pretrained and j == 2:
                continue  # preserve explicit 0/1 voicing
            if valid.any():
                self.mean[j] = x[valid, j].mean()
                self.scale[j] = max(float(x[valid, j].std()), 1e-5)
        return self

    def clean(self, x):
        x = np.asarray(x, dtype=np.float32).copy()
        if not self.pretrained:
            voiced = x[:, 2] > .5
            x[~voiced, 0] = np.nan
            # Undefined differences at voicing transitions do not enter fitting.
            x[~(voiced & np.r_[False, voiced[:-1]]), 1] = np.nan
        return x

    def transform(self, x):
        x = (self.clean(x) - self.mean) / self.scale
        return np.nan_to_num(x, nan=0., posinf=0., neginf=0.).astype(np.float32)

    def state(self):
        return dict(feature=self.feature, pretrained=self.pretrained, mean=self.mean, scale=self.scale)

    @classmethod
    def restore(cls, state):
        value = cls(state['feature'], state['pretrained'])
        value.mean, value.scale = np.asarray(state['mean']), np.asarray(state['scale'])
        return value


def load_arrays(ids, config):
    result = {}
    for number in ids:
        if config['architecture'] == 'M5':
            path = OLD/f'cache/wav_{number}.npy'
            result[number] = np.load(path).astype(np.float32)
        else:
            with np.load(OLD/f'cache/{number}.npz') as cache:
                result[number] = cache['acoustic'][:, COLUMNS[config['features']]].astype(np.float32)
        if result[number].ndim != 2 or not len(result[number]):
            raise ValueError(f'Invalid acoustic array for record {number}')
    return result


def samples(records, arrays, config, task, dense=False, class_map=None):
    class_map = class_map or mapping()
    rows, counts = [], Counter()
    for number, x in arrays.items():
        rec = records[number]
        if task == 'oracle' and not dense:
            for event in gold_events(rec, class_map, config['target_radius']):
                center = int(np.clip(round(event['time'] / config['frame_seconds']), 0, len(x)-1))
                rows.append((number, center, ['S', 'F'].index(event['label'])))
                counts[event['label']] += 1
        else:
            centers = np.arange(0, len(x), config['prediction_stride'])
            y = labels_at(rec, centers * config['frame_seconds'], class_map, config['target_radius'])
            counts.update(CLASSES[v] if v >= 0 else 'IGNORE' for v in y)
            for center, label in zip(centers.tolist(), y.tolist()):
                if dense or label != IGNORE:
                    rows.append((number, center, int(label > 0) if task == 'detector' and label >= 0 else label))
    total = sum(counts.values())
    return rows, dict(counts=dict(counts), total=total, ignore_fraction=counts['IGNORE']/total if total else None)


class Windows(torch.utils.data.Dataset):
    def __init__(self, arrays, rows, config):
        self.arrays, self.rows, self.config = arrays, rows, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        n, center, y = self.rows[i]
        x = window(self.arrays[n], center, self.config['context'], self.config['frame_seconds'])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
