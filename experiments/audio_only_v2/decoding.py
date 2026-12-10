"""Decode the full waveform before applying any evaluation mask."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from .dataset import labels_at, gold_events, IGNORE
from .metrics import event_counts, aggregate_event


def smooth(probabilities, times, seconds):
    if seconds <= 0 or len(times) < 2:
        return probabilities.copy()
    length = max(1, round(seconds / float(np.median(np.diff(times)))))
    length += 1 - length % 2
    return uniform_filter1d(probabilities, size=length, axis=0, mode='nearest')


def decode(probabilities, times, settings):
    p = np.asarray(probabilities)
    times = np.asarray(times)
    if not len(times):
        return []
    if p.shape != (len(times), 3) or not np.isfinite(p).all():
        raise ValueError('Expected finite N x [NONE,S,F] probabilities')
    p = smooth(p, times, settings['smooth_seconds'])
    candidate = []
    thresholds = np.array([settings['threshold_s'], settings['threshold_f']])
    kind = p[:, 1:].argmax(1)+1
    if settings['method'] in ('legacy', 'smooth'):
        confidence = 1-p[:, 0]
        active = np.where(confidence >= thresholds[kind-1], kind, 0)
        start = 0
        for end in range(1, len(active)+1):
            if end < len(active) and active[end] == active[start]:
                continue
            if active[start]:
                index = start+int(np.argmax(confidence[start:end]))
                candidate.append(dict(index=index, time=float(times[index]), label=['NONE', 'S', 'F'][active[start]],
                                      confidence=float(p[index, active[start]])))
            start = end
    elif settings['method'] == 'peaks':
        for cls in (1, 2):
            # Padding admits peaks at the endpoints. Flat plateaus yield one midpoint.
            padded = np.r_[-1., p[:, cls], -1.]
            peaks = find_peaks(padded, height=thresholds[cls-1])[0]-1
            for index in peaks:
                if 0 <= index < len(times) and kind[index] == cls:
                    candidate.append(dict(index=int(index), time=float(times[index]), label=['NONE', 'S', 'F'][cls],
                                          confidence=float(p[index, cls])))
    else:
        raise ValueError('Unknown decoder')
    selected = []
    for event in sorted(candidate, key=lambda e: (-e['confidence'], e['time'], e['label'])):
        if all(abs(event['time']-prev['time']) >= settings['min_distance']-1e-9 for prev in selected):
            selected.append(event)
    return sorted(selected, key=lambda e: e['time'])


def decode_stream(stream, settings):
    if 'detector' not in stream:
        return decode(stream['probabilities'], stream['times'], settings)
    detector = stream['detector']
    p = np.column_stack((detector[:, 0], detector[:, 1], np.zeros(len(detector))))
    settings = dict(settings, threshold_s=settings['event_threshold'], threshold_f=settings['event_threshold'])
    events = decode(p, stream['times'], settings)
    for event in events:
        # Stage 2 receives the window at a detector-selected position, never a gold position.
        q = stream['classifier'][event['index']]
        cls = int(q.argmax())
        event['label'] = ['S', 'F'][cls]
        event['confidence'] = float(detector[event['index'], 1]*q[cls])
        event['class_confidence'] = float(q[cls])
    return events


def evaluate(streams, records, class_map, radius, settings):
    per_tolerance = {str(t): {} for t in (.05, .1, .2)}
    predictions, coverage = {}, {}
    for number, stream in streams.items():
        predicted = decode_stream(stream, settings)  # labels/coverage unavailable here
        gold = gold_events(records[number], class_map, radius)
        keep = labels_at(records[number], [e['time'] for e in predicted], class_map, radius) != IGNORE
        scored = [e for e, allowed in zip(predicted, keep) if allowed]
        predictions[str(number)] = predicted
        coverage[str(number)] = dict(predicted_total=len(predicted), scored_predictions=len(scored),
                                     unscored_predictions=len(predicted)-len(scored), scored_gold=len(gold),
                                     target_gold_total=sum(e['label'] in class_map for e in records[number]['events']))
        for tolerance in (.05, .1, .2):
            per_tolerance[str(tolerance)][str(number)] = event_counts(gold, scored, tolerance)
    return dict(metrics={t: aggregate_event(list(rows.values())) for t, rows in per_tolerance.items()},
                per_record=per_tolerance, predictions=predictions, coverage=coverage)
