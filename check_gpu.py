"""Quick diagnostics only: imports and a tiny CUDA tensor, never training."""
import argparse,importlib,importlib.metadata,json,os,platform,shutil,subprocess,sys
from pathlib import Path

def diagnose(check_imports=False):
    result=dict(platform=platform.platform(),system=platform.system(),python=sys.version,
                executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,
                wsl=bool(os.environ.get('WSL_DISTRO_NAME')),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    config=Path(sys.prefix)/'pyvenv.cfg'
    result['venv_config']=config.read_text() if config.exists() else None
    smi=shutil.which('nvidia-smi')
    if smi:
        try:
            process=subprocess.run([smi,'--query-gpu=name,driver_version,memory.total,memory.free','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
            result['nvidia_smi']=process.stdout.strip() or process.stderr.strip()
            result['nvidia_smi_exit_code']=process.returncode
        except (OSError,subprocess.TimeoutExpired) as error:
            result['nvidia_smi_error']=str(error)
    else:
        result['nvidia_smi']='not available'
    try:
        import torch
        result.update(torch=torch.__version__,torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cuda_available=torch.cuda.is_available(),cuda_device_count=torch.cuda.device_count())
        if result['cuda_available']:
            value=torch.ones((16,16),device='cuda')
            answer=(value+value).sum()
            torch.cuda.synchronize()
            result.update(cuda_tensor_ok=answer.item()==512,gpu_name=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),free_total_bytes=list(torch.cuda.mem_get_info()))
            del value,answer
        else:
            result['cuda_tensor_ok']=False
    except Exception as error:
        result.update(cuda_tensor_ok=False,torch_error=str(error))
    if check_imports:
        result['imports']={}
        for name in ('numpy','scipy','sklearn','soundfile','parselmouth','pocketsphinx','cmudict','pyphen','joblib','matplotlib','transformers'):
            try:
                module=importlib.import_module(name)
                result['imports'][name]=dict(ok=True,version=getattr(module,'__version__',None))
            except Exception as error:
                result['imports'][name]=dict(ok=False,error=str(error))
        try:
            from transformers import Wav2Vec2Model
            result['imports']['Wav2Vec2Model']=dict(ok=True)
        except Exception as error:
            result['imports']['Wav2Vec2Model']=dict(ok=False,error=str(error))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda',action='store_true'); parser.add_argument('--imports',action='store_true'); parser.add_argument('--json',type=Path)
    args=parser.parse_args(); result=diagnose(args.imports)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True); args.json.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    failed_imports=any(not item['ok'] for item in result.get('imports',{}).values())
    sys.exit(1 if failed_imports or result.get('torch_error') or (args.require_cuda and not result.get('cuda_tensor_ok')) else 0)
