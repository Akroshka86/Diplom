"""Additional acoustic measurements shared by corpus preparation and inference."""
import numpy as np
import parselmouth

from acoustics import RATE
from whisper_features import word_vector


def enrich(signal, words, frames):
    sound = parselmouth.Sound(signal, sampling_frequency=RATE)
    track = sound.to_pitch_ac(time_step=.01, pitch_floor=50., pitch_ceiling=800.,
                              very_accurate=True)
    hz = track.selected_array['frequency'].copy()
    hz[hz <= 0] = np.nan
    times = track.xs()
    voiced = hz[np.isfinite(hz)]
    center = np.median(voiced) if len(voiced) else 150.
    st = 12*np.log2(hz/center)
    for w in words:
        for n in w['nuclei']:
            a, b = np.searchsorted(times, (n['start'], n['end']))
            values = st[a:b]
            valid = values[np.isfinite(values)]
            thirds = [part[np.isfinite(part)] for part in np.array_split(values, 3)]
            medians = [float(np.median(p)) if len(p) else 0. for p in thirds]
            n.update(praat_pitch=float(np.median(valid)) if len(valid) else 0.,
                     praat_span=float(np.ptp(valid)) if len(valid) else 0.,
                     praat_early=medians[1]-medians[0], praat_late=medians[2]-medians[1],
                     praat_voicing=len(valid)/max(1,len(values)),
                     praat_complete=int(all(len(p) for p in thirds)),
                     short_nucleus=int(n['end']-n['start'] <= .03))
            n.update(word_vector(frames,w['start'],w['end']))
            vector = word_vector(frames,n['start'],n['end'])
            n.update({k.replace('whisper_', 'nucleus_'):v for k,v in vector.items()})
        if 'boundary' in w:
            w['boundary'].update({k:w['boundary'].get(k,0.) or 0.
                                 for k in ('longest_quiet','preceding_lengthening','restart_pitch')})
