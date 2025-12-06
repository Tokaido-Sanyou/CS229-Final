import os
import socket
from dataclasses import dataclass
from typing import Any, Callable,Iterable,List, Optional,Sequence
import torch
import torch.multiprocessing as mp
try:
    import torch.distributed as dist
except ImportError:
    dist = None

@dataclass
class DistributedContext:
    """Lightweight container describing the current distributed runtime."""
    rank: int=0
    local_rank: int = 0
    world_size: int=1
    device: torch.device = torch.device('cpu')
    initialized: bool=False
    backend: Optional[str] = None

    @property
    def is_distributed(self) -> bool:
        return self.initialized and self.world_size > 1

    @classmethod
    def standalone(cls,dev: Optional[torch.device]=None) -> 'DistributedContext':
        res = dev or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return cls(device=res)

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.is_distributed and dist is not None:
            dist.barrier()

    def log(self, mes: str) -> None:
        pre = f'[rank {self.rank}/{self.world_size}]'
        if self.is_primary or os.environ.get('TOKENIZER_DIST_DEBUG'):
            print(f'{pre} {mes}')

def _distributed_worker(loc_ran: int, dev: Sequence[str], bac: str, tar: Callable[[DistributedContext],Any], arg: Sequence[Any], kwa: dict, ret_lis) -> None:
    dev_1 = torch.device(dev[loc_ran])
    if dev_1.type == 'cuda':
        torch.cuda.set_device(dev_1)
    glo_ran=int(os.environ.get('RANK', loc_ran))
    wor_siz=len(dev)
    dist.init_process_group(backend=bac, rank=glo_ran, world_size=wor_siz)
    ctx = DistributedContext(rank=glo_ran, local_rank=loc_ran,world_size=wor_siz, device=dev_1, initialized=True, backend=bac)
    try:
        res=tar(ctx, *arg, **kwa)
        if ret_lis is not None and ctx.is_primary:
            ret_lis.append(res)
    finally:
        dist.destroy_process_group()

def launch_distributed(tar: Callable[[DistributedContext], Any],dev: Optional[Sequence[str]]=None, *, bac: Optional[str]=None,arg: Sequence[Any]=(),kwa: Optional[dict]=None, ret_res: bool=False) -> Any:
    """Launch ``target`` across the requested devices and return rank-0 output."""
    dev = _resolve_devices(dev)
    kwa = kwa or {}
    if len(dev) <= 1:
        ctx = DistributedContext.standalone(torch.device(dev[0]))
        return tar(ctx,*arg, **kwa)
    if dist is None:
        raise RuntimeError('torch.distributed is not available but multiple devices were requested.')
    inf_bac = bac
    if inf_bac is None:
        inf_bac = 'nccl' if any(('cuda' in dev for dev_1 in dev)) else 'gloo'
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    if 'MASTER_PORT' not in os.environ:
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as soc:
            soc.bind(('',0))
            os.environ['MASTER_PORT'] = str(soc.getsockname()[1])
    man = mp.Manager() if ret_res else None
    ret_lis = man.list() if man else None
    mp.spawn(_distributed_worker,args=(dev, inf_bac, tar,arg, kwa, ret_lis),nprocs=len(dev), join=True)
    if ret_lis:
        return ret_lis[0] if ret_lis else None
    return None

def all_gather_object(dat: Any,ctx: DistributedContext) -> List[Any]:
    if not ctx.is_distributed or dist is None:
        return [dat]
    gat: List[Any] = [None for _ in range(ctx.world_size)]
    dist.all_gather_object(gat,dat)
    return gat

def _resolve_devices(raw: Optional[Sequence[str]]) -> List[str]:
    if not raw:
        def_var='cuda' if torch.cuda.is_available() else 'cpu'
        return [def_var]
    if len(raw) == 1 and raw[0].lower() == 'auto':
        if torch.cuda.is_available():
            return [f'cuda:{idx}' for idx in range(torch.cuda.device_count())]
        return ['cpu']
    return [entry.strip() for ent in raw if ent.strip()]

def broadcast_object(dat: Any,ctx: DistributedContext, src: int=0) -> Any:
    if not ctx.is_distributed or dist is None:
        return dat
    pay = [dat if ctx.rank == src else None]
    dist.broadcast_object_list(pay, src=src)
    return pay[0]

def shard_indices(tot: int,ctx: DistributedContext) -> List[int]:
    ind=list(range(tot))
    if not ctx.is_distributed:
        return ind
    return ind[ctx.rank::ctx.world_size]

def merge_sets(loc_set: Iterable[Any],ctx: DistributedContext) -> set:
    mer=set(loc_set)
    if not ctx.is_distributed or dist is None:
        return mer
    gat=all_gather_object(mer, ctx)
    uni=set()
    for chu in gat:
        uni |= set(chu)
    return uni