"""Reuse INNER probabilities to tune decoding without training a model."""
import argparse
from pathlib import Path
import numpy as np
import joblib
from .common import HERE, ROOT, read, save, digest, progress
from .run import load_selection, decoder_candidates, input_provenance
from .dataset import load_annotations
from .decoding import evaluate
from .training import save_bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result', type=Path, required=True, help='Completed inner result only')
    args = p.parse_args()
    args.result = args.result.resolve()
    old = load_selection(args.result)
    if old['config']['mode'] == 'oracle':
        p.error('Oracle probabilities do not describe an audio stream')
    records, proof = load_annotations()
    if old['study_fingerprint'] != digest(input_provenance(old['config'], proof)):
        p.error('Code/data/environment changed since the saved probabilities')
    source = ROOT/old.get('probability_source', str((args.result.parent/'probabilities').relative_to(ROOT)))
    streams = {}
    for path in source.glob('*.npz'):
        with np.load(path) as arrays:
            streams[int(path.stem)] = {key: arrays[key] for key in arrays.files}
    if set(streams) != set(old['split']['validation']):
        p.error('Only the complete INNER validation probability set may tune decoding')
    config = dict(old['config'], experiment='decoding', decoder_profile='tune')
    options = decoder_candidates(config)
    evaluations = [evaluate(streams, records, config['class_mapping'], config['target_radius'], option) for option in options]
    scores = [e['metrics']['0.1']['macro_f1'] for e in evaluations]
    best = max(range(len(scores)), key=lambda i: scores[i] if scores[i] is not None else -1.)
    signature = digest(dict(parent=old['signature'], config=config, decoders=options))
    run_id = 'decoding_'+signature[:20]
    dest = HERE/'results'/run_id
    if (dest/'result.json').exists():
        print('Already completed:', dest)
        return
    pipeline = joblib.load(ROOT/old['pipeline'])
    pipeline.update(config=config, decoder=options[best])
    model_path = HERE/'checkpoints'/run_id/'pipeline.joblib'
    save_bundle(model_path, pipeline)
    result = dict(old, run_id=run_id, signature=signature, config=config, decoder=options[best],
                  evaluation=evaluations[best], pipeline=str(model_path.relative_to(ROOT)),
                  probability_source=str(source.relative_to(ROOT)),
                  decoder_scores=[dict(settings=d, metrics=e['metrics']['0.1']) for d,e in zip(options, evaluations)],
                  training_reused_from=old['run_id'])
    save(dest/'result.json', result)
    progress(run_id, 'completed', result=str(dest/'result.json'))
    print(dest/'result.json')


if __name__ == '__main__':
    main()
