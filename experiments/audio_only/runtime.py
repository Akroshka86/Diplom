"""Explicit device selection and portable state for local experiments."""
from contextlib import nullcontext
import torch

def add_device_arguments(parser):
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--amp', action='store_true', help='CUDA float16 autocast and gradient scaling')

def resolve_device(name='auto', require_cuda=False):
    if require_cuda and name == 'cpu':
        raise ValueError('--require-cuda conflicts with --device cpu')
    available = torch.cuda.is_available()
    if (name == 'cuda' or require_cuda) and not available:
        raise RuntimeError(f'CUDA required but unavailable. torch={torch.__version__}, compiled CUDA={torch.version.cuda}. Run check_gpu.py in .venv-gpu.')
    device = torch.device('cuda' if available and name != 'cpu' else 'cpu')
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        print(f'CUDA: {torch.cuda.get_device_name(device)}; free {free/2**30:.2f} GiB / total {total/2**30:.2f} GiB', flush=True)
    else:
        print('Device: CPU', flush=True)
    return device

def autocast(device, enabled=False):
    return torch.autocast('cuda', dtype=torch.float16) if enabled and device.type == 'cuda' else nullcontext()

def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key,item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value

def atomic_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    torch.save(cpu_tree(payload), pending)
    pending.replace(path)

def gpu_memory(device):
    if device.type != 'cuda':
        return {}
    free,total = torch.cuda.mem_get_info(device)
    return dict(gpu_allocated_mb=torch.cuda.memory_allocated(device)/2**20,
                gpu_peak_mb=torch.cuda.max_memory_allocated(device)/2**20,
                gpu_free_mb=free/2**20, gpu_total_mb=total/2**20)
