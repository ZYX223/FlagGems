"""Hygon three-input last-dimension cat and canonical-RNE dual output."""
import triton
import triton.language as tl
from flag_gems.ops.addmm import _canonicalize_prerounded_tf32, round_tf32_rne

@triton.jit
def cat_rne_dual(X0, X1, X2, RAW, ROUNDED, BATCH, ROWS,
                 W0:tl.constexpr,W1:tl.constexpr,W2:tl.constexpr,
                 S00:tl.constexpr,S01:tl.constexpr,S02:tl.constexpr,
                 S10:tl.constexpr,S11:tl.constexpr,S12:tl.constexpr,
                 S20:tl.constexpr,S21:tl.constexpr,S22:tl.constexpr,
                 BLOCK:tl.constexpr):
    part=tl.program_id(1)
    pos=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    if part==0:
        x=X0;w=W0;start=0;s0=S00;s1=S01;s2=S02
    elif part==1:
        x=X1;w=W1;start=W0;s0=S10;s1=S11;s2=S12
    else:
        x=X2;w=W2;start=W0+W1;s0=S20;s1=S21;s2=S22
    col=pos%w
    row=(pos//w)%ROWS
    batch=pos//(w*ROWS)
    mask=pos<BATCH*ROWS*w
    off=batch*s0+row*s1+col*s2
    value=tl.load(x+off,mask=mask,other=0.)
    dest=(batch*ROWS+row)*(W0+W1+W2)+start+col
    raw_bits=value.to(tl.uint32,bitcast=True)
    tl.store(RAW.to(tl.pointer_type(tl.uint32))+dest,raw_bits,mask=mask)
    rounded=_canonicalize_prerounded_tf32(round_tf32_rne(value))
    tl.store(ROUNDED+dest,rounded,mask=mask)

# Host integration for the Hygon-only fused producer. Opt-in, scoped below ATen autograd.
from contextlib import nullcontext
import importlib
import torch
from torch.utils._python_dispatch import TorchDispatchMode
_addmm=importlib.import_module('flag_gems.ops.addmm')

def fingerprint(x):
    return (x.device,x.dtype,x.data_ptr(),x.storage_offset(),tuple(x.shape),tuple(x.stride()),x._version)

class PendingPair:
    def __init__(self,raw,shadow):
        self.raw=raw;self.shadow=shadow;self.signature=fingerprint(raw)
    def take(self,raw):
        valid=fingerprint(raw)==self.signature
        value=self.shadow if valid else None
        self.clear()
        return value
    def clear(self):
        self.raw=None;self.shadow=None;self.signature=None

def eligible_cat(xs,dim):
    if len(xs)!=3 or xs[0].ndim not in (2,3) or torch.is_inference_mode_enabled():return False
    first=xs[0]
    if dim not in (-1,first.ndim-1):return False
    if not all(x.ndim==first.ndim and x.shape[:-1]==first.shape[:-1] and min(x.shape)>0
               and x.dtype==torch.float32 and x.device==first.device and x.device.type=='cuda'
               and not x.is_conj() and not x.is_neg() and min(x.stride())>=0 for x in xs):return False
    if _addmm.runtime.device.vendor_name!='hygon':return False
    if _addmm.float32_dot_precision(first.dtype,first.dtype,first.device.type)!='tf32':return False
    k=sum(x.shape[-1] for x in xs);m=first.numel()//first.shape[-1]
    # Generic lower bound for the original q8 tiled route, not a workload shape list.
    return m>=512 and k>=128 and k%32==0 and m*k>=2**23 and 4*(m*k+k*256)<=2*1024**3

def cat_with_rne(xs):
    first=xs[0];batch=first.shape[0] if first.ndim==3 else 1;rows=first.shape[-2]
    widths=[x.shape[-1] for x in xs]
    strides=[x.stride() if x.ndim==3 else (rows*x.stride(0),*x.stride()) for x in xs]
    shape=(*first.shape[:-1],sum(widths));raw=torch.empty(shape,device=first.device,dtype=first.dtype)
    rounded=torch.empty_like(raw)
    cat_rne_dual[(triton.cdiv(batch*rows*max(widths),1024),3)](
        *xs,raw,rounded,batch,rows,*widths,*[s for stride in strides for s in stride],BLOCK=1024,num_warps=4)
    return raw,rounded

def paired_addmm_eligible(bias,a,b,kwargs):
    alpha=kwargs.get('alpha',1);beta=kwargs.get('beta',1)
    precision=_addmm.float32_dot_precision(a.dtype,b.dtype,a.device.type)
    return (_addmm._use_prerounded_inputs(bias,a,b,None,precision,alpha,beta)
            and _addmm._use_tiled_kernel(True,a,b))

def addmm_with_rne(bias,a,b,shadow,**kwargs):
    assert paired_addmm_eligible(bias,a,b,kwargs)
    return _addmm._addmm_impl(bias,a,b,None,kwargs.get('beta',1),kwargs.get('alpha',1),canonical_a=shadow)

class CatRneMode(TorchDispatchMode):
    def __init__(self,counts=None,annotation=None):
        super().__init__();self.pending=None;self.counts=counts if counts is not None else {}
        self.annotation=annotation or (lambda name:nullcontext())
    def count(self,name):self.counts[name]=self.counts.get(name,0)+1
    def drop(self):
        if self.pending is not None:
            self.pending.clear();self.pending=None;self.count('released_unused')
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func is torch.ops.aten.cat.default:
            self.drop()
            xs=args[0];dim=args[1] if len(args)>1 else kwargs.get('dim',0)
            if eligible_cat(xs,dim):
                with self.annotation('cat'):
                    raw,shadow=cat_with_rne(xs)
                self.pending=PendingPair(raw.reshape(-1,raw.shape[-1]),shadow.reshape(-1,shadow.shape[-1]))
                self.count('cat_fused');return raw
        elif func is torch.ops.aten.addmm.default and self.pending is not None:
            bias,a,b=args[:3];shadow=self.pending.take(a);self.pending=None
            if shadow is not None and paired_addmm_eligible(bias,a,b,kwargs):
                with self.annotation('addmm'):result=addmm_with_rne(bias,a,b,shadow,**kwargs)
                self.count('addmm_paired');return result
            self.count('addmm_fallback')
        return func(*args,**kwargs)
    def __exit__(self,*args):
        try:return super().__exit__(*args)
        finally:self.drop()
