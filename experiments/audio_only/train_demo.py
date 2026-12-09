"""Train a demonstration model on all recordings after comparative evaluation."""
import json,time,joblib,numpy as np
from run import arrays,fit,BYID
from data import OUT,save
from infer import infer
selection=json.loads((OUT/'configs/demo_selection.json').read_text(encoding='utf-8'))
arch=selection['architecture']; feature=selection['features']; context=selection['context']
results=[json.loads(p.read_text(encoding='utf-8')) for p in (OUT/'predictions').glob(f'{arch}_{feature}_{context:g}_fold*.json')]
epochs=int(np.median([run['epochs'] for r in results for run in r['runs']]))
thresholds=np.median([r['thresholds'] for r in results],axis=0).tolist()
ids=sorted(BYID); data=arrays(ids,feature,arch); model=fit(data,ids,[],arch,context,17,epochs)
model.update(feature=feature,thresholds=thresholds,usage='Demonstration trained on all 46 records; scientific metrics are OOF')
joblib.dump(model,OUT/'models/demo.joblib',compress=3)
start=time.perf_counter(); result=infer(BYID[5]['path'],OUT/'models/demo.joblib'); seconds=time.perf_counter()-start
save(OUT/'demo_prediction.json',dict(audio=BYID[5]['path'],inference_seconds_including_features=seconds,training_usage=model['usage'],**result))
print('demo complete',arch,seconds,flush=True)
