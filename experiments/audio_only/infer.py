"""CLI with an audio path as its sole data input; no corpus or text access."""
import argparse,json,time
from pathlib import Path
import joblib,numpy as np,torch
from data import OUT,SIGN,PAUSE,audio,features,wav_features
from architectures import Network,columns,forest_features
from scoring import decode,family
from runtime import add_device_arguments,resolve_device,autocast

def infer(path,model_path,device=None,amp=False):
 device=torch.device(device or "cpu")
 bundle=joblib.load(model_path); signal=audio(path)
 x=wav_features(signal,device=device,amp=amp) if bundle['arch']=='M5' else features(signal)[:,columns(bundle['feature'])]
 x=(x-bundle['mean'])/bundle['scale']; centers=np.arange(0,len(x),2); times=centers*.02
 half=round(bundle['context']/.02)//2; probabilities=[[],[]]
 model=None
 if bundle['arch']!='M1':
  model=Network(bundle['arch'],bundle['dim']).to(device); model.load_state_dict(bundle['state']); model.eval()
 torch.set_num_threads(2)
 with torch.inference_mode():
  for start in range(0,len(centers),256):
   idx=np.clip(centers[start:start+256,None]+np.arange(-half,half+1)[None],0,len(x)-1)
   batch=x[idx]
   if model:
    with autocast(device,amp): logits=model(torch.tensor(batch,dtype=torch.float32,device=device))
    ps=[v.float().softmax(1).cpu().numpy() for v in logits]
   else:
    ps=[]
    for h,labels in enumerate((SIGN,PAUSE)):
     p=np.zeros((len(batch),len(labels))); estimator=bundle['models'][h]
     p[:,estimator.classes_]=estimator.predict_proba(forest_features(batch)); ps.append(p)
   for h in range(2): probabilities[h].append(ps[h])
 out={}
 for h,(name,labels) in enumerate((('signs',SIGN),('pauses',PAUSE))):
  events=decode(np.concatenate(probabilities[h]),times,labels,bundle['thresholds'][h],h)
  for e in events:
   e['end']=min(e['end'],len(signal)/16000); e['family']=family(e['label'])
   e['register']=e['label'][1] if e['family'] in ('F','R','A') else None
  out[name]=events
 return out

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('audio',type=Path)
 parser.add_argument('--model',type=Path,default=OUT/'models/demo.joblib'); parser.add_argument('-o','--output',type=Path,required=True)
 add_device_arguments(parser)
 args=parser.parse_args(); device=resolve_device(args.device,args.require_cuda)
 result=infer(args.audio,args.model,device=device,amp=args.amp)
 args.output.write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding='utf-8')
