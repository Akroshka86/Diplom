"""Plan-only by default. --execute is required to start a user-requested series."""
import argparse
import json
from pathlib import Path
from .common import read, ROOT, configuration, file_hash
from .plans import candidates
from .run import execute, load_selection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['oracle', 'pooling', 'context', 'training', 'two_stage', 'final', 'features', 'wav2vec'], required=True)
    p.add_argument('--stage', choices=['inner', 'outer'], default='inner')
    p.add_argument('--fold', nargs='+', type=int, choices=range(5), default=list(range(5)))
    p.add_argument('--seed', nargs='+', type=int, default=[17, 29, 43])
    p.add_argument('--architectures', nargs='+', choices=['M1', 'M2', 'M3', 'M4', 'M5'])
    p.add_argument('--selection-index', type=Path)
    p.add_argument('--device', choices=['cuda', 'cpu', 'auto'], default='cuda')
    p.add_argument('--require-cuda', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--cohort', help='Name of final comparison; default derives from selection-index hash')
    p.add_argument('--all-candidates', action='store_true', help='Outer evaluation of predeclared inner variants, without selecting by outer scores')
    args = p.parse_args()
    index = read(args.selection_index) if args.selection_index else None
    jobs = []
    for fold in args.fold:
        parents, selections = {}, {}
        if index:
            entries = index['by_fold'].get(str(fold))
            if not entries:
                p.error(f'Missing inner selections for fold {fold}')
            for arch, reference in entries.items():
                path = ROOT/reference['selected_result']
                if file_hash(path) != reference['selected_sha256']:
                    p.error('Selection index hash mismatch')
                selections[arch] = load_selection(path)
                parents[arch] = selections[arch]['config']
        if args.stage == 'outer':
            if args.all_candidates:
                if index:
                    p.error('--all-candidates and --selection-index are mutually exclusive')
                from .common import HERE, digest
                variants=[load_selection(path) for path in sorted((HERE/'results').glob('*/result.json'))
                          if read(path).get('stage')=='inner' and read(path)['config']['experiment']==args.experiment
                          and read(path)['fold']==fold]
                if args.architectures:
                    variants=[v for v in variants if v['config']['architecture'] in args.architectures]
                seen=set()
                if not variants:
                    p.error(f'No completed inner variants for fold {fold}')
                for selected in variants:
                    key=digest(selected['config'])
                    if key in seen:
                        p.error('Multiple versions of a candidate found; use explicit selection artifacts')
                    seen.add(key)
                    for seed in ([17] if selected['config']['architecture']=='M1' else args.seed):
                        jobs.append((fold,seed,selected['config'],selected))
                continue
            if not index:
                p.error('Outer series requires an INNER selection index')
            for arch in args.architectures or sorted(selections):
                if arch not in selections:
                    p.error(f'Missing selection for {arch}')
                for seed in ([17] if arch == 'M1' else args.seed):
                    jobs.append((fold, seed, parents[arch], selections[arch]))
        else:
            if args.experiment == 'features' and not index:
                p.error('Feature ablations require architectures selected on inner validation (--selection-index)')
            for config in candidates(args.experiment, args.architectures or (sorted(parents) if parents else None), parents):
                config['amp'] = args.amp or config['amp']
                jobs.append((fold, config['selection_seed'], config, None))
    print(json.dumps(dict(jobs=len(jobs), training_requested=args.execute,
          plan=[dict(fold=f, seed=s, architecture=c['architecture'], mode=c['mode'], pooling=c['pooling'], context=c['context'], features=c['features'], lr=c['lr']) for f,s,c,_ in jobs]), indent=2))
    if args.execute:
        cohort = (args.cohort or ('selected_'+file_hash(args.selection_index)[:12] if args.selection_index else None)) if args.stage == 'outer' else None
        if args.all_candidates and args.cohort:
            p.error('Fixed variants must retain separate configuration identities; omit --cohort')
        for fold, seed, config, selected in jobs:
            device = 'cpu' if config['architecture'] == 'M1' else args.device
            execute(config, fold, seed, args.stage, device, args.require_cuda and device != 'cpu', args.resume, selected, cohort)


if __name__ == '__main__':
    main()
