"""Rate-matched local reference models. Not official external implementations."""
import random,math
import torch
from torch import nn
from torch.nn import functional as F
from .models import ImageEncoder,ImageDecoder,mlp
from .channels import pack,unpack,channel,normalize,draw_snr
from .data import loader
from .training import append_csv

class Reference(nn.Module):
    def __init__(self,c,method):
        super().__init__();self.c=c;self.method=method;self.d=2*(c['index_uses']+max(c['latent_uses']));d=self.d
        self.enc=ImageEncoder(c,d if method=='deepjscc_reference' else 2*d);self.dec=ImageDecoder(c,d);self.rec=mlp(2*d+3,512,d)
        if method=='ldm_reference':self.denoise=mlp(2*d+1,512,d)
    def forward(self,x,l,kind,snr,csi=0.,g=None):
        c=self.c;n=2*(l+c['index_uses']);raw=self.enc(x);kl=x.new_zeros(())
        if self.method=='deepjscc_reference':z=raw
        else:
            mu,lv=raw.chunk(2,1);lv=lv.clamp(-12,8);z=mu+torch.randn_like(mu)*torch.exp(.5*lv);kl=.5*(mu.square()+lv.exp()-1-lv).sum(1).mean()
        u=normalize(pack(z[:,:n]),c['power']);y,h=channel(u,kind,snr,c['rician_k_db'],csi,g)
        eq=y*h.conj()/(h.abs().square()+1e-3)
        r=self.rec(torch.cat([F.pad(unpack(y),(0,self.d-n)),F.pad(unpack(eq),(0,self.d-n)),unpack(h),torch.full((len(x),1),n/self.d,device=x.device)],1));extra=x.new_zeros(())
        if self.method=='ldm_reference':
            # Compact conditional latent diffusion reference, 10-step schedule.
            steps=10;betas=torch.linspace(.01,.15,steps,device=x.device);alpha=1-betas;abar=alpha.cumprod(0)
            if self.training:
                t=torch.randint(steps,(len(x),),device=x.device);eps=torch.randn_like(z);a=abar[t,None];noisy=a.sqrt()*z.detach()+(1-a).sqrt()*eps
                e=self.denoise(torch.cat([noisy,r,t[:,None]/steps],1));extra=F.mse_loss(e,eps);r=(noisy-(1-a).sqrt()*e)/a.sqrt()
            else:
                zz=torch.randn_like(r)
                for t in reversed(range(steps)):
                    e=self.denoise(torch.cat([zz,r,torch.full((len(x),1),t/steps,device=x.device)],1));zz=(zz-betas[t]/(1-abar[t]).sqrt()*e)/alpha[t].sqrt()
                    if t:zz=zz+betas[t].sqrt()*torch.randn_like(zz)
                r=zz
        return self.dec(r),kl,extra
    @torch.no_grad()
    def infer(self,x,l,kind,snr,csi=0.,g_index=None,g_latent=None):
        y,_,_=self(x,l,kind,snr,csi,g_latent);return dict(image=y,mode=torch.ones(len(x),device=x.device,dtype=torch.long),tx=torch.ones(len(x),device=x.device,dtype=torch.bool))

def train_reference(c,ds,device,out,method):
    out.mkdir(parents=True,exist_ok=True);m=Reference(c,method).to(device);opt=torch.optim.AdamW(m.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay']);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['epochs']);best=math.inf;stale=0
    for ep in range(c['epochs']):
        losses=[]
        for train,key in [(True,'train'),(False,'val')]:
            m.train(train);total=n=0
            with torch.set_grad_enabled(train):
                for x,_,_ in loader(ds[key],c,train):
                    x=x.to(device);y,kl,extra=m(x,random.choice(c['latent_uses']),random.choice(c['channels']),draw_snr(c,len(x),device));loss=(F.mse_loss(x,y,reduction='sum')/len(x) if c['distance_reduction']=='sum' else F.mse_loss(x,y))+c['lambda_prior']*kl+extra
                    if train:opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),c['clip']);opt.step()
                    total+=float(loss.detach())*len(x);n+=len(x)
            losses.append(total/n)
        sch.step();append_csv(out/'training.csv',dict(epoch=ep+1,train_loss=losses[0],val_loss=losses[1]))
        if losses[1]<best:best=losses[1];stale=0;torch.save(m.state_dict(),out/'model.pt')
        else:stale+=1
        if stale>=c['patience']:break
    m.load_state_dict(torch.load(out/'model.pt',map_location=device,weights_only=True));return m.eval()
