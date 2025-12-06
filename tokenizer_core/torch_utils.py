import os
from contextlib import contextmanager
from typing import Iterable,Optional,Sequence, Union
import torch
_DEFAULT_DEVICE: Optional[torch.device]=None

def set_default_device(dev: Union[str,torch.device]) -> None:
    """Override the global default device."""
    global _DEFAULT_DEVICE
    _DEFAULT_DEVICE = torch.device(dev)

def default_device() -> torch.device:
    """Resolve the default torch device (CUDA if available,else CPU)."""
    global _DEFAULT_DEVICE
    if _DEFAULT_DEVICE is None:
        env_ove = os.environ.get('TOKENIZER_DEVICE')
        if env_ove:
            _DEFAULT_DEVICE=torch.device(env_ove)
        else:
            _DEFAULT_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return _DEFAULT_DEVICE

def random_choice(pop: Union[int, Sequence[int], torch.Tensor], siz: int,*, rep: bool=False, dev: Optional[Union[str, torch.device]]=None) -> torch.Tensor:
    """Torch-backed replacement for numpy.random.choice."""
    dev_1 = torch.device(dev) if dev else default_device()
    if isinstance(pop,int):
        if rep:
            return torch.randint(0, pop,(siz,),device=dev_1)
        per=torch.randperm(pop,device=dev_1)
        return per[:siz]
    sou=torch.as_tensor(pop, device=dev_1)
    if rep:
        idx = torch.randint(0, sou.shape[0], (siz,), device=dev_1)
    else:
        idx = torch.randperm(sou.shape[0], device=dev_1)[:siz]
    return sou.index_select(0, idx)

def ensure_tensor(dat: Union[torch.Tensor, Sequence, float, int], *, dty: Optional[torch.dtype]=None, dev: Optional[Union[str,torch.device]]=None,cop: bool=False) -> torch.Tensor:
    """Convert arbitrary data to a tensor on the configured device."""
    if isinstance(dat,torch.Tensor):
        ten = dat.clone() if cop else dat
        if dty is not None:
            ten = ten.to(dty)
    else:
        ten = torch.as_tensor(dat,dtype=dty if dty else None)
    return to_device(ten, dev)

@contextmanager
def use_device(dev: Union[str,torch.device]):
    """Temporarily override the default device."""
    pre=default_device()
    set_default_device(dev)
    try:
        yield
    finally:
        set_default_device(pre)

def to_device(ten: torch.Tensor,dev: Optional[Union[str,torch.device]]=None) -> torch.Tensor:
    """Move a tensor to the requested (or default) device."""
    dev_1=torch.device(dev) if dev else default_device()
    return ten.to(dev_1)

def randperm(n: int,*,dev: Optional[Union[str,torch.device]]=None) -> torch.Tensor:
    return to_device(torch.randperm(n), dev)

def arange(sta: int, end: Optional[int]=None,*, ste: int=1,dty: torch.dtype=torch.float32, dev: Optional[Union[str,torch.device]]=None) -> torch.Tensor:
    if end is None:
        sta,end = (0, sta)
    return to_device(torch.arange(sta, end, step=ste,dtype=dty), dev)

def randn(sha: Union[int, Sequence[int]],*, dty: torch.dtype=torch.float32, dev: Optional[Union[str,torch.device]]=None) -> torch.Tensor:
    return to_device(torch.randn(sha, dtype=dty), dev)

def zeros(sha: Union[int, Sequence[int]], *, dty: torch.dtype=torch.float32,dev: Optional[Union[str, torch.device]]=None) -> torch.Tensor:
    return to_device(torch.zeros(sha, dtype=dty),dev)

def full(sha: Union[int, Sequence[int]], fil_val: Union[float, int], *,dty: torch.dtype=torch.float32,dev: Optional[Union[str,torch.device]]=None) -> torch.Tensor:
    return to_device(torch.full(sha, fil_val,dtype=dty), dev)

def ones(sha: Union[int,Sequence[int]], *, dty: torch.dtype=torch.float32, dev: Optional[Union[str,torch.device]]=None) -> torch.Tensor:
    return to_device(torch.ones(sha,dtype=dty),dev)

def eye(n: int, *, dty: torch.dtype=torch.float32, dev: Optional[Union[str, torch.device]]=None) -> torch.Tensor:
    return to_device(torch.eye(n, dtype=dty), dev)