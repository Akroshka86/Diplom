"""Frozen Whisper base.en word representations pooled using word timestamps."""
from functools import lru_cache
import numpy as np

from acoustics import ROOT, RATE

MODEL_DIR = ROOT / ".cache/asr-base-en"
EMBEDDING_FIELDS = tuple(f"whisper_{i}" for i in range(512))


@lru_cache(maxsize=1)
def encoder():
    from ctranslate2.models import Whisper
    from faster_whisper.feature_extractor import FeatureExtractor
    if not (MODEL_DIR / "model.bin").is_file():
        raise FileNotFoundError(f"Place the Systran/faster-whisper-base.en model in {MODEL_DIR}, "
                                "or use --model results/model_context.joblib.")
    return Whisper(str(MODEL_DIR), device="cpu", compute_type="int8", intra_threads=3), FeatureExtractor()


def encode_audio(signal):
    # Quantized representations can change with BLAS reduction order. Match
    # training's thread limit during corpus extraction and CLI inference too.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        return _encode_audio(signal)


def _encode_audio(signal):
    from ctranslate2 import StorageView
    model, extractor = encoder()
    parts = []
    for core in range(0,len(signal),20*RATE):
        begin = max(0,core-5*RATE)
        end = min(len(signal),core+25*RATE)
        samples = np.pad(signal[begin:end], (0,30*RATE-(end-begin)))
        mel = extractor(samples,padding=0)
        encoded = np.asarray(model.encode(StorageView.from_array(np.ascontiguousarray(mel[None]))))[0]
        start = (core-begin)//320
        length = (min(20*RATE,len(signal)-core)+319)//320
        parts.append(encoded[start:start+length].copy())
    return np.concatenate(parts)


def word_vector(frames, start, end):
    left = min(len(frames)-1,max(0,round(start*50)))
    right = min(len(frames),max(left+1,round(end*50)))
    return dict(zip(EMBEDDING_FIELDS,frames[left:right].mean(axis=0).tolist(),strict=True))
