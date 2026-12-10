"""Configuration, atomic artifacts, provenance and progress (no work on import)."""
import hashlib
import json
import platform
from pathlib import Path
from filelock import FileLock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / 'audio_only'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def configuration(path=None, **overrides):
    result = read(HERE / 'configs/base.json')
    if path:
        result.update(read(path))
    result.update({k: v for k, v in overrides.items() if v is not None})
    if result['mode'] not in ('oracle', 'detection', 'two_stage'):
        raise ValueError('Unknown task mode')
    if result['frame_seconds'] != .02:
        raise ValueError('Existing acoustic caches have a fixed 20 ms frame step')
    for key in ('prediction_stride', 'batch_size', 'max_epochs', 'patience', 'width', 'hidden'):
        if not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if result['inner_folds'] not in (2, 3) or not 0 <= result['inner_fold'] < result['inner_folds']:
        raise ValueError('Choose a fixed inner fold from 2 or 3 group splits')
    if result['architecture'] not in ('M1','M2','M3','M4','M5') or result['features'] not in ('F1','F2','F3','F4'):
        raise ValueError('Unknown architecture or feature group')
    if result['pooling'] not in ('mean','center','attention') or result['scheduler'] not in ('none','plateau'):
        raise ValueError('Unknown pooling or scheduler')
    if result['max_windows_per_epoch'] is not None and result['max_windows_per_epoch'] < 1:
        raise ValueError('max_windows_per_epoch must be null or positive')
    if result['balance'] not in ('weights', 'sampler', 'none'):
        raise ValueError('Choose class weights OR sampling, not both')
    for key in ('context', 'lr', 'batch_size', 'max_epochs', 'patience', 'clip'):
        if result[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if not 0 <= result['dropout'] < 1:
        raise ValueError('dropout must be in [0,1)')
    if result['architecture'] == 'M5' and result['features'] != 'F4':
        raise ValueError('M5 uses frozen wav2vec; F4 is its experiment identifier')
    return result


def versions():
    import importlib.metadata
    packages = {}
    for name in ('torch', 'numpy', 'scipy', 'scikit-learn', 'transformers', 'soundfile', 'praat-parselmouth'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages)


def code_hashes():
    files = list(HERE.rglob('*.py')) + [OLD/'data.py', OLD/'runtime.py', ROOT/'prosody_marks.py']
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(files)}


def progress(run_id, status, **details):
    with FileLock(str(HERE/'progress.json.lock')):
        path = HERE/'progress.json'
        obj = read(path) if path.exists() else {'schema': 1, 'runs': {}}
        obj.setdefault('runs', {})[run_id] = dict(status=status, **details)
        if status == 'running':
            obj['training_started'] = True
        obj['status'] = 'experiments_in_progress' if any(r['status']=='running' for r in obj['runs'].values()) else 'experiments_recorded'
        save(path, obj)


def legacy_features(signal, architecture, device, amp):
    # Legacy data.py has absolute imports; delay importing it until audio inference.
    import sys
    if str(OLD) not in sys.path:
        sys.path.append(str(OLD))
    from experiments.audio_only.data import features, wav_features
    return wav_features(signal, device=device, amp=amp) if architecture == 'M5' else features(signal)


def load_audio(path):
    import sys
    if str(OLD) not in sys.path:
        sys.path.append(str(OLD))
    from experiments.audio_only.data import audio
    return audio(path)
