"""One explicitly selected experiment/fold/seed. Inner selection precedes outer evaluation."""
import argparse
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from filelock import FileLock
from experiments.audio_only.runtime import resolve_device
from .common import HERE, OLD, ROOT, read, save, digest, code_hashes, configuration, versions, progress, file_hash
from .dataset import load_annotations, mapping, splits, load_arrays, samples, gold_events
from .training import fit, predict, save_bundle
from .decoding import evaluate
from .metrics import classification, aggregate_oracle

EXPERIMENTS = ['oracle', 'pooling', 'context', 'training', 'decoding', 'two_stage', 'final', 'features', 'wav2vec']


def input_provenance(config, proof):
    files = [OLD/f'cache/{n}.npz' for n in range(1, 47)]
    if config['architecture'] == 'M5':
        files += [OLD/f'cache/wav_{n}.npy' for n in range(1, 47)]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError('Precomputed cache required; nothing is built automatically: '+missing[0])
    return dict(annotation=proof, code=code_hashes(), environment=versions(),
                decoder_config=file_hash(HERE/'configs/decoders.json'),
                pretrained_provenance=file_hash(OLD/'configs/encoder.json') if config['architecture']=='M5' else None,
                cache_files=[dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in files])


def dense_streams(pipeline, arrays, config, device):
    # Prediction positions depend solely on acoustic array lengths, never labels.
    rows = [(n, int(c), -100) for n, x in arrays.items() for c in range(0, len(x), config['prediction_stride'])]
    if pipeline['mode'] == 'two_stage':
        detector = predict(pipeline['detector'], arrays, rows, device)
        classifier = predict(pipeline['classifier'], arrays, rows, device)
        probabilities = np.column_stack((detector[:, 0], detector[:, 1, None]*classifier))
    else:
        probabilities = predict(pipeline['model'], arrays, rows, device)
    streams = {}
    row_numbers = np.array([r[0] for r in rows])
    centers = np.array([r[1] for r in rows])
    for number in arrays:
        ix = row_numbers == number
        streams[number] = dict(times=centers[ix]*config['frame_seconds'], probabilities=probabilities[ix])
        if pipeline['mode'] == 'two_stage':
            streams[number].update(detector=detector[ix], classifier=classifier[ix])
    return streams


def oracle_evaluation(bundle, arrays, records, config, device):
    rows, _ = samples(records, arrays, config, 'oracle', class_map=config['class_mapping'])
    probabilities = predict(bundle, arrays, rows, device)
    counts, streams = {}, {}
    for number in arrays:
        ix = [i for i, r in enumerate(rows) if r[0] == number]
        truth = [rows[i][2] for i in ix]
        p = probabilities[ix]
        counts[str(number)] = classification(truth, p.argmax(1), ['S', 'F'])
        events = gold_events(records[number], config['class_mapping'], config['target_radius'])
        streams[number] = dict(times=np.array([rows[i][1]*config['frame_seconds'] for i in ix]),
                               reference_times=np.array([e['time'] for e in events]),
                               probabilities=p, targets=np.array(truth, dtype=np.int64))
    return dict(metrics=aggregate_oracle(list(counts.values())), per_record=counts), streams


def store_streams(directory, streams):
    directory.mkdir(parents=True, exist_ok=True)
    for number, stream in streams.items():
        path = directory/f'{number}.npz'
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as out:
            np.savez_compressed(out, **stream)
        tmp.replace(path)


def decoder_candidates(config):
    candidates = read(HERE/'configs/decoders.json')[config['decoder_profile']]
    if not candidates or len(candidates) > 12:
        raise ValueError('Predefine a small decoder candidate list (1–12)')
    return candidates


def load_selection(path):
    selected = read(path)
    if 'selected_result' in selected:
        result_path = ROOT/selected['selected_result']
        if file_hash(result_path) != selected['selected_sha256']:
            raise ValueError('Selection artifact changed')
        selected = read(result_path)
    if selected.get('stage') != 'inner' or selected.get('status') != 'completed':
        raise ValueError('Only a completed INNER validation result can select an outer configuration')
    return selected


def execute(config, fold, seed, stage, device_name='cuda', require_cuda=False, resume=False, selection=None, cohort=None):
    if stage not in ('inner', 'outer', 'overfit'):
        raise ValueError('Invalid stage')
    if stage == 'outer' and selection is None:
        raise ValueError('Outer evaluation requires an inner selection artifact')
    if stage != 'outer' and seed != config['selection_seed']:
        raise ValueError('Preliminary selection uses one fixed seed; final outer runs use 17/29/43')
    device = resolve_device(device_name, require_cuda or config['architecture'] != 'M1')
    if config['architecture'] == 'M1':
        device = torch.device('cpu')
    records, proof = load_annotations()
    if set(records) != set(range(1, 47)):
        raise ValueError('This protocol requires exactly the 46 original recordings')
    config = dict(config, class_mapping=mapping())
    split = splits(records, config, read(HERE/'configs/duplicate_groups.json')['groups'])[fold]
    provenance = input_provenance(config, proof)
    study = digest(provenance)
    if selection:
        if selection['fold'] != fold or selection['study_fingerprint'] != study or selection['config'] != config:
            raise ValueError('Selection belongs to different fold/code/data/environment/configuration; rerun inner validation')
        if selection['split'] != split:
            raise ValueError('Split changed since selection')
    request = dict(config=config, fold=fold, seed=seed, stage=stage, split=split, study_fingerprint=study,
                   annotation_fingerprint=digest(proof), cohort=cohort)
    signature = digest(request)
    run_id = f"{config['experiment']}_{config['mode']}_{config['architecture']}_{config['features']}_{config['pooling']}_{config['context']:g}_fold{fold}_seed{seed}_{stage}_{signature[:12]}"
    output = HERE/'results'/run_id
    checkpoints = HERE/'checkpoints'/run_id
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output/'run.lock'), timeout=0):
        if (output/'result.json').exists():
            result = read(output/'result.json')
            if result.get('signature') != signature:
                raise ValueError('Existing result signature mismatch')
            progress(run_id, 'completed', result=str(output/'result.json'))
            print('Already completed:', output, flush=True)
            return result
        if (output/'request.json').exists() and not resume:
            raise FileExistsError('Interrupted run exists; use --resume')
        save(output/'request.json', dict(request, signature=signature, device=str(device), provenance=provenance))
        progress(run_id, 'running', stage=stage, result=str(output/'result.json'))
        started = time.perf_counter()
        try:
            train = split['train'] if stage == 'outer' else split['inner_train']
            valid = [] if stage == 'outer' else split['validation']
            evaluate_ids = split['test'] if stage == 'outer' else valid
            arrays = load_arrays(sorted(set(train+evaluate_ids)), config)
            fitted = {}
            tasks = {'detector': 'detector', 'classifier': 'oracle'} if config['mode'] == 'two_stage' else {'model': config['mode']}
            if stage == 'overfit' and config['mode'] == 'two_stage':
                raise ValueError('Use oracle or three-class mode for the overfit test')
            for name, task in tasks.items():
                schedule = selection['training'][name] if selection else None
                fitted[name] = fit(arrays, records, train, valid, config, task, seed, checkpoints/name,
                                   signature+':'+name, device, resume=resume,
                                   fixed_epochs=schedule['best_epoch'] if schedule else None,
                                   lr_schedule=schedule['learning_rates'] if schedule else None, overfit=stage == 'overfit')
            pipeline = dict(fitted, mode=config['mode'], config=config)
            training = {name: dict(best_epoch=b['best_epoch'], learning_rates=[r['learning_rate'] for r in b['history']],
                                   parameters=b['parameters'], seconds=b['seconds']) for name, b in fitted.items()}
            if stage == 'overfit':
                # Evaluate the exact saved subset in eval mode, no separate corpus/test score.
                selected_rows = read(checkpoints/'model/window_counts.json')['overfit_rows']
                p = predict(fitted['model'], {n: arrays[n] for n in train}, selected_rows, device)
                targets = [r[2] for r in selected_rows]
                evaluation = classification(targets, p.argmax(1), fitted['model']['labels'])
                store_streams(output/'probabilities', {0: dict(probabilities=p, targets=np.asarray(targets), rows=np.asarray(selected_rows))})
                decoder, decoder_scores = None, []
            else:
                eval_arrays = {n: arrays[n] for n in evaluate_ids}
                if config['mode'] == 'oracle':
                    evaluation, streams = oracle_evaluation(fitted['model'], eval_arrays, records, config, device)
                    decoder, decoder_scores = None, []
                else:
                    streams = dense_streams(pipeline, eval_arrays, config, device)
                    candidates = [selection['decoder']] if selection else decoder_candidates(config)
                    decoded = [evaluate(streams, records, config['class_mapping'], config['target_radius'], d) for d in candidates]
                    decoder_scores = [dict(settings=d, metrics=e['metrics']['0.1']) for d, e in zip(candidates, decoded)]
                    best = max(range(len(candidates)), key=lambda i: decoded[i]['metrics']['0.1']['macro_f1'] if decoded[i]['metrics']['0.1']['macro_f1'] is not None else -1.)
                    decoder, evaluation = candidates[best], decoded[best]
                store_streams(output/'probabilities', streams)
            pipeline['decoder'] = decoder
            save_bundle(checkpoints/'pipeline.joblib', pipeline)
            result = dict(request, signature=signature, run_id=run_id, status='completed',
                          evaluation=evaluation, decoder=decoder, decoder_scores=decoder_scores, training=training,
                          elapsed_seconds=time.perf_counter()-started, pipeline=str((checkpoints/'pipeline.joblib').relative_to(ROOT)),
                          scientific=stage == 'outer', diagnostic=stage == 'overfit' or config['mode'] == 'oracle')
            if stage == 'overfit':
                result['memorization_diagnostic'] = dict(target_accuracy=.95, accuracy=evaluation['accuracy'],
                    reached=evaluation['accuracy'] is not None and evaluation['accuracy']>=.95,
                    interpretation='95% is a diagnostic convention; failure is not proof of an architecture defect')
            save(output/'result.json', result)
            progress(run_id, 'completed', result=str(output/'result.json'))
            print('Completed:', output, flush=True)
            return result
        except (Exception, KeyboardInterrupt) as error:
            progress(run_id, 'interrupted', error=f'{type(error).__name__}: {error}', stage=stage)
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=EXPERIMENTS)
    p.add_argument('--architecture', choices=['M1', 'M2', 'M3', 'M4', 'M5'])
    p.add_argument('--features', choices=['F1', 'F2', 'F3', 'F4'])
    p.add_argument('--context', type=float)
    p.add_argument('--pooling', choices=['mean', 'center', 'attention'])
    p.add_argument('--mode', choices=['oracle', 'detection', 'two_stage'])
    p.add_argument('--fold', type=int, choices=range(5), required=True)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', choices=['cuda', 'cpu', 'auto'], default='cuda')
    p.add_argument('--require-cuda', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--amp', action='store_true', default=None)
    p.add_argument('--stage', choices=['inner', 'outer'], default='inner')
    p.add_argument('--config', type=Path)
    p.add_argument('--selection', type=Path)
    return p


def main():
    p = parser()
    args = p.parse_args()
    fields = ('experiment', 'architecture', 'features', 'context', 'pooling', 'mode', 'amp')
    selected = load_selection(args.selection) if args.selection else None
    if args.stage == 'outer':
        if selected is None:
            p.error('--stage outer requires --selection from INNER validation')
        config = selected['config']
        if args.config or any(getattr(args, f) is not None and getattr(args, f) != config[f] for f in fields):
            p.error('Outer parameters must come unchanged from selection')
    else:
        if selected:
            p.error('--selection is only for outer evaluation')
        if not args.experiment and not args.config:
            p.error('Explicit --experiment or --config required; no automatic experiment')
        config = configuration(args.config, **{f: getattr(args, f) for f in fields})
        if args.mode is None and args.config is None:
            config['mode'] = 'oracle' if args.experiment == 'oracle' else 'two_stage' if args.experiment == 'two_stage' else 'detection'
    execute(config, args.fold, args.seed, args.stage, args.device, args.require_cuda, args.resume, selected)


if __name__ == '__main__':
    main()
