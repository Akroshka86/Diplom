"""Small targeted studies; no Cartesian grid across all research factors."""
from .common import configuration


def candidates(experiment, architectures=None, parents=None):
    architectures = architectures or (['M5'] if experiment == 'wav2vec' else ['M1', 'M2', 'M3', 'M4'] if experiment in ('oracle', 'final') else ['M2', 'M3', 'M4'])
    result = []
    for arch in architectures:
        base = dict(parents[arch]) if parents and arch in parents else configuration()
        base.update(experiment=experiment, architecture=arch)
        base['mode'] = 'oracle' if experiment == 'oracle' else 'detection'
        if experiment == 'pooling':
            if arch == 'M1':
                continue
            changes = [dict(pooling=p) for p in ('mean', 'center', 'attention')]
        elif experiment == 'context':
            changes = [dict(context=t) for t in (.3, .5, 1., 3.)]
        elif experiment == 'training':
            changes = [dict(lr=lr) for lr in (.003, .001, .0003)]
        elif experiment == 'two_stage':
            changes = [dict(mode=mode) for mode in ('detection', 'two_stage')]
        elif experiment == 'features':
            if arch == 'M5':
                raise ValueError('M5 is a separate pretrained-factor experiment')
            changes = [dict(features=f) for f in ('F1', 'F2', 'F3', 'F4')]
        elif experiment in ('oracle', 'final', 'wav2vec'):
            changes = [{}]
        else:
            raise ValueError('Use redecode CLI for decoder-only studies')
        for change in changes:
            candidate = dict(base, **change)
            # Validate the resulting settings without modifying base or sibling candidates.
            result.append(configuration(**candidate))
    return result
