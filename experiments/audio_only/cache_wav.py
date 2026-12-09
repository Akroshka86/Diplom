"""Cache a frozen public acoustic encoder, without transcript inputs."""
import json,numpy as np
from data import OUT,audio,wav_features
for r in json.loads((OUT/'targets.json').read_text(encoding='utf-8')):
 path=OUT/f"cache/wav_{r['id']}.npy"
 if not path.exists(): np.save(path,wav_features(audio(r['path'])))
 print('wav2vec',r['id'],flush=True)
