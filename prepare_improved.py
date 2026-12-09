"""Reconstruct aligned nuclei and cache additional features on fixed gold rows."""
import json
import re
from hashlib import sha256
from pathlib import Path
from collections import defaultdict

from acoustics import ROOT, extract, read_audio
from build_rich_examples import decode, recover_spelling
from experiment import TEST, make_record, read_reference
from train_context_prosody import read_rows, populate_context
from whisper_features import encode_audio
from improved_features import enrich

CACHE = ROOT / '.cache/improved'
SOURCES = ['rich_examples.jsonl','rich_extensions.jsonl','rich_recovered.jsonl']


def load():
    CACHE.mkdir(exist_ok=True,parents=True)
    rows = sum((read_rows(ROOT/'data'/name) for name in SOURCES),[])
    populate_context(rows)
    pages = {}
    for name in ('rich_dialogues.txt','rich_pdf_reference.txt','rich_remaining.txt'):
        pages.update(read_reference(name))
    for n, tail in read_reference('rich_extensions.txt').items():
        pages[n] += '\n\n'+tail
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['record']].append(row)
    audit = []
    for rec, sample in sorted(grouped.items()):
        audio = next((ROOT/'Dataset/Dataset').glob(f'{rec}_*.mp3'))
        signature = sha256((pages[rec]+json.dumps(sample,sort_keys=True)).encode()+audio.read_bytes()
                           +Path(__file__).read_bytes()+(ROOT/'improved_features.py').read_bytes()).hexdigest()
        path = CACHE/f'{rec}.json'
        cached = json.loads(path.read_text()) if path.exists() else {}
        if cached.get('signature') != signature:
            words = []
            for part, passage in enumerate(pages[rec].split('\n\n'),1):
                annotated = re.sub(r'\[P[123]\]','|',passage)
                annotated = re.sub(r'\[[A-Z0-9+]+\]','',annotated)
                result = make_record(rec,annotated,words[-1]['end'] if words else 0.)
                for idx,w in enumerate(result['words']):
                    w.update(part=part,index=idx)
                words.extend(result['words'])
            signal = read_audio(audio)
            extract(signal,words,extended=True,contours=True)
            recover_spelling(words)
            enrich(signal,words,encode_audio(signal))
            keyed = {(w['part'],w['index']):w for w in words}
            for row in sample:
                word = keyed[row['passage'],row['word']]
                if word['text'] != row['text'] or abs(word['start']-row['start']) > .021:
                    raise ValueError(f'Alignment changed at {rec}, {row["text"]}')
                if row['task']=='syllable':
                    nucleus = next(n for n in word['nuclei'] if n['char']==row['char'])
                    row['nucleus_start'],row['nucleus_end'] = nucleus['start'],nucleus['end']
                    row['features'].update({k:v for k,v in nucleus.items()
                        if k.startswith(('praat_','whisper_','nucleus_')) or k=='short_nucleus'})
                else:
                    row['features'].update({k:word['boundary'][k] for k in
                                           ('longest_quiet','preceding_lengthening','restart_pitch')})
            cached = dict(signature=signature,rows=sample)
            pending = path.with_suffix('.tmp')
            pending.write_text(json.dumps(cached,allow_nan=False),encoding='utf-8')
            pending.replace(path)
        grouped[rec] = cached['rows']
        print('Features',rec,flush=True)
        if rec not in TEST:
            audit.extend(r for r in cached['rows'] if r['task']=='syllable' and
                         (r['features']['short_nucleus'] or not r['features']['praat_complete']))
    (ROOT/'results/alignment_review.json').write_text(json.dumps([
        {k:v for k,v in r.items() if k!='features'} for r in audit],indent=1),encoding='utf-8')
    return sorted(sum(grouped.values(),[]),key=lambda r:(r['record'],r['passage'],r['word'],r.get('char',-1)))


if __name__=='__main__':
    load()
