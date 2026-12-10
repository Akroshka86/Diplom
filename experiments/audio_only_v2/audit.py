"""Static metadata audit only: never opens audio/features and never fits a model."""
from collections import Counter
import argparse
import numpy as np
from .common import HERE, OLD, read, save, configuration
from .dataset import load_annotations, mapping, labels_at, gold_events, splits, half_width, IGNORE


def audit():
    records, proof = load_annotations()
    source = read(OLD/'dataset_audit.json')
    original = read(OLD/'targets.json')
    config = configuration()
    class_map = mapping()
    counts = Counter(e['label'] for r in records.values() for e in r['events'])
    frames, usable = Counter(), Counter()
    by_record = []
    old_conflicts = 0
    for number, record in records.items():
        times = np.arange(0, record['duration'], config['frame_seconds']*config['prediction_stride'])
        target = labels_at(record, times, class_map, config['target_radius'])
        summary = Counter('IGNORE' if y == IGNORE else ['NONE', 'S', 'F'][y] for y in target)
        frames.update(summary)
        usable.update(e['label'] for e in gold_events(record, class_map, config['target_radius']))
        occupied = np.full(len(times), '', dtype=object)
        for event in record['events']:
            active = np.abs(times-event['time']) <= .04+1e-9
            old_conflicts += int(np.sum(active & (occupied != '') & (occupied != event['label'])))
            occupied[active] = event['label']
        by_record.append(dict(record=number, frames=dict(summary), explicit_none_intervals=len(record['none_intervals'])))
    manifest = splits(records, config, read(HERE/'configs/duplicate_groups.json')['groups'])
    return dict(records=len(records), duration_seconds=sum(r['duration'] for r in records.values()),
        raw_sign_counts=dict(counts), raw_S=counts['S'], raw_F=sum(counts[c] for c in ('FH', 'FL', 'FM')),
        excluded_F_like={'FR': counts['FR']}, usable_SF_after_conflict_masks=dict(usable),
        explicit_none_intervals=sum(len(r['none_intervals']) for r in records.values()),
        frame_counts=dict(frames), ignore_fraction=frames['IGNORE']/sum(frames.values()), by_record=by_record,
        legacy_conflicting_frame_assignments=old_conflicts,
        legacy_pause_events=sum(len(r['events'][1]) for r in original),
        legacy_zero_length_pauses=sum(e['start'] == e['end'] for r in original for e in r['events'][1]),
        legacy_coverage_assumption=source['negative_coverage'], legacy_limitations=source['limitations'],
        context_grid={str(t): dict(frames=2*half_width(t)+1, center_index=half_width(t),
                                  timestamp_span=2*half_width(t)*.02) for t in (.3, .5, 1., 3.)},
        split_manifest=manifest, provenance=proof,
        interpretation='Counts are from labels/metadata, not new model results; times remain forced-alignment proxies. NONE restricted to explicit source none nuclei, not whole legacy words.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=str(HERE/'diagnostics/metadata_audit.json'))
    args = p.parse_args()
    result = audit()
    save(args.output, result)
    print({k: result[k] for k in ('records', 'raw_S', 'raw_F', 'usable_SF_after_conflict_masks', 'frame_counts', 'legacy_zero_length_pauses')})


if __name__ == '__main__':
    main()
