"""Production inference accepts audio and a saved detection pipeline; no targets/ASR."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from experiments.audio_only.runtime import resolve_device
from .common import load_audio, legacy_features, save
from .dataset import COLUMNS
from .training import predict
from .decoding import decode_stream


def infer_signal(signal, pipeline, device):
    if pipeline['mode'] == 'oracle':
        raise ValueError('Oracle classifier is diagnostic; it cannot perform event detection alone')
    config = pipeline['config']
    x = legacy_features(signal, config['architecture'], device, config['amp'])
    if config['architecture'] != 'M5':
        x = x[:, COLUMNS[config['features']]]
    centers = np.arange(0, len(x), config['prediction_stride'])
    rows = [(0, int(c), -100) for c in centers]
    arrays = {0: x}
    if pipeline['mode'] == 'two_stage':
        detector = predict(pipeline['detector'], arrays, rows, device)
        classifier = predict(pipeline['classifier'], arrays, rows, device)
        stream = dict(times=centers*config['frame_seconds'], detector=detector, classifier=classifier,
                      probabilities=np.column_stack((detector[:, 0], detector[:, 1, None]*classifier)))
    else:
        stream = dict(times=centers*config['frame_seconds'], probabilities=predict(pipeline['model'], arrays, rows, device))
    return decode_stream(stream, pipeline['decoder']), stream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio', type=Path)
    p.add_argument('--pipeline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--probabilities', type=Path)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    p.add_argument('--require-cuda', action='store_true')
    args = p.parse_args()
    device = resolve_device(args.device, args.require_cuda)
    if args.output.exists() or (args.probabilities and args.probabilities.exists()):
        p.error('Choose new output files; existing predictions are preserved')
    pipeline = joblib.load(args.pipeline)
    events, stream = infer_signal(load_audio(args.audio), pipeline, device)
    save(args.output, dict(mode='audio_only_detection', events=events, registers='F register collapsed by S/F task'))
    if args.probabilities:
        args.probabilities.parent.mkdir(parents=True, exist_ok=True)
        with args.probabilities.open('wb') as out:
            np.savez_compressed(out, **stream)


if __name__ == '__main__':
    main()
