import math
import torch

def cn(shape,device,g=None):
    return torch.complex(torch.randn(shape,device=device,generator=g),torch.randn(shape,device=device,generator=g))/math.sqrt(2)

def pack(z): return torch.view_as_complex(z.contiguous().reshape(z.shape[0],-1,2))
def unpack(z): return torch.view_as_real(z).flatten(1)

def normalize(u,power=1.):
    # Eq. 14-15: minibatch estimator of expected power, not per-image norm.
    return u*torch.sqrt(torch.as_tensor(power,device=u.device)/u.abs().square().mean().clamp_min(1e-10))

def channel(u,kind,snr,k_db=5.,csi_var=0.,g=None):
    b=u.shape[0]; dev=u.device
    if kind=='awgn': h=torch.ones(b,1,device=dev,dtype=u.dtype)
    elif kind=='rayleigh': h=cn((b,1),dev,g)
    elif kind=='rician':
        k=10**(k_db/10);h=math.sqrt(k/(1+k))+cn((b,1),dev,g)/math.sqrt(1+k)
    else: raise ValueError(kind)
    snr=torch.as_tensor(snr,device=dev).reshape(-1,1)
    y=h*u+cn(u.shape,dev,g)*torch.sqrt(10**(-snr/10))
    # Always draw CSI error, including at variance zero, to pair channel draws.
    hh=h+math.sqrt(csi_var)*cn(h.shape,dev,g)
    return y,hh

def draw_snr(c,b,device):
    low,high=c['train_snr'];return torch.rand(b,device=device)*(high-low)+low
