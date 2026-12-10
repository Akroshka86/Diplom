"""Selection exclusively from saved INNER validation results, never outer metrics."""
import argparse
from pathlib import Path
from .common import HERE, ROOT, read, save, file_hash


def validation_score(result):
    if result.get('stage') != 'inner' or result.get('status') != 'completed':
        raise ValueError('Selection accepts only completed inner results')
    evaluation = result['evaluation']['metrics']
    return evaluation['macro_f1'] if result['config']['mode'] == 'oracle' else evaluation['0.1']['macro_f1']


def select_candidates(paths, mode, experiments=None, architectures=None):
    groups = {}
    for path in sorted(paths):
        result = read(path)
        if result.get('stage') != 'inner' or result['config']['mode'] != mode:
            continue
        config = result['config']
        if experiments and config['experiment'] not in experiments:
            continue
        if architectures and config['architecture'] not in architectures:
            continue
        score = validation_score(result)
        if score is not None:
            groups.setdefault((result['fold'], config['architecture']), []).append((score, path, result))
    chosen = {}
    for (fold, architecture), candidates in groups.items():
        if len({r['study_fingerprint'] for _, _, r in candidates}) != 1:
            raise ValueError('Do not select across changed data/code/library versions; use a consistent experiment set')
        _, path, result = max(candidates, key=lambda x: (x[0], str(x[1])))
        chosen.setdefault(str(fold), {})[architecture] = dict(selected_result=str(path.relative_to(ROOT)),
                selected_sha256=file_hash(path), validation_macro_f1=validation_score(result))
    return dict(mode=mode, selection_basis='inner validation only', by_fold=chosen)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['oracle', 'detection', 'two_stage'], required=True)
    p.add_argument('--experiments', nargs='+')
    p.add_argument('--architectures', nargs='+', choices=['M1', 'M2', 'M3', 'M4', 'M5'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    selection = select_candidates(list((HERE/'results').glob('*/result.json')), args.mode, args.experiments, args.architectures)
    if not selection['by_fold']:
        p.error('No eligible INNER results')
    expected_architectures = set(args.architectures or next(iter(selection['by_fold'].values())))
    if not args.allow_partial and (set(selection['by_fold']) != set(map(str, range(5))) or
            any(set(v) != expected_architectures for v in selection['by_fold'].values())):
        p.error('Need all five folds and the same architectures; --allow-partial is diagnostic only')
    if args.output.exists() and read(args.output) != selection:
        p.error('Selection already exists with different contents; choose a new output')
    save(args.output, selection)
    print(args.output)


if __name__ == '__main__':
    main()
