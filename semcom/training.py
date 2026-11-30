"""Algorithm 1, stages, checkpointing, and independently trained evaluator."""
import csv,random,math
from pathlib import Path
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from .channels import draw_snr
from .data import loader
from .models import System,Concepts

@contextmanager
def frozen(m):
    state=m.training; flags=[p.requires_grad for p in m.parameters()]
    m.eval()
    for p in m.parameters():p.requires_grad_(False)
    try:yield
    finally:
        m.train(state)
        for p,f in zip(m.parameters(),flags):p.requires_grad_(f)

def mean_gate(x,gate):return (x*gate.float()).mean()
def squared_distance(x,y,c):
    """Squared Euclidean norm per sample, Eqs. (37), (52), (53)."""
    d=(x-y).flatten(1).square()
    return d.sum(1) if c['distance_reduction']=='sum' else d.mean(1)
def attr_loss(r,a):return F.binary_cross_entropy(r,a)

def semantic_loss(m,x,y,a):
    s,r,logits,_=m.concepts(x);c=m.c
    sem=squared_distance(s,m.kb.k[y],c).mean()+c['lambda_cls']*F.cross_entropy(logits,y)
    exp=attr_loss(r,a)
    return sem+c['lambda_exp']*exp,(s,r)

def generative_loss(m,x,y,kenc,kdec,r,gate,l,kind,snr):
    c=m.c;z,mu,lv=m.cvae.encode(x,kenc);prior=.5*(mu.square()+lv.exp()-1-lv).sum(1).mean()
    gen=m.cvae.decode(torch.randn_like(z),kdec)
    rec=m.cvae.decode(m.cvae.transmit(z,l,kind,snr),kdec) if l>=c['min_latent_uses'] else None
    with frozen(m.concepts):
        sg,rg,yg,_=m.concepts(gen)
        g=mean_gate(squared_distance(sg,m.kb.k[y],c)+c['lambda_gcls']*F.cross_entropy(yg,y,reduction='none'),gate)
        xai=c['omega_g']*mean_gate(1-F.cosine_similarity(r.detach(),rg),gate)
        recon=gen.new_zeros(())
        if rec is not None:
            _,rr,_,_=m.concepts(rec);recon=mean_gate(squared_distance(x,rec,c),gate)
            xai=xai+c['omega_r']*mean_gate(1-F.cosine_similarity(r.detach(),rr),gate)
    xw=0. if m.method in ('no_explanation_loss','skb_reference') else c['lambda_x']
    return c['lambda_r']*recon+c['lambda_g']*g+xw*xai+c['lambda_prior']*prior

def objective(m,x,y,a,stage,kind,snr,l):
    c=m.c
    if stage=='index':
        v=torch.randint(c['max_ids'],(len(x),),device=x.device);return m.protection(m.index(v,kind,snr),v)
    if stage=='semantic':return semantic_loss(m,x,y,a)[0]
    if stage=='cvae':
        with frozen(m.concepts),torch.no_grad():_,r,_,_=m.concepts(x)
        return generative_loss(m,x,y,m.kb.k[y],m.kb.k[y],r,torch.ones_like(y,dtype=torch.bool),l,kind,snr)
    sem,(s,r)=semantic_loss(m,x,y,a);scores,kbar=m.kb.align(s,r,m.weight);v=scores.argmax(1)
    if m.method=='skb_reference':
        # Reference variant uses only source classifier to select class.
        v=m.concepts.classifier(s).argmax(1);kbar=m.kb.k[v]
    align=F.cross_entropy(scores/c['tau'],y);logits=m.index(v,kind,snr);conf,vh=logits.softmax(1).max(1)
    gate=(conf>=c['tau_v'])&(vh==v)&(v==y)
    if m.method=='skb_reference':gate=(vh==v)&(v==y)
    prot=m.protection(logits,v)
    gen=generative_loss(m,x,y,kbar,m.kb.k[vh],r,gate,l,kind,snr)
    return sem+c['lambda_a']*align+c['lambda_p']*prot+gen

def train_epoch(m,dl,stage,device,opt=None,validation=False):
    m.train(opt is not None);total=0.;n=0;c=m.c
    with torch.set_grad_enabled(opt is not None):
        for x,y,a in dl:
            x,y,a=x.to(device),y.to(device),a.to(device)
            # BatchNorm ResNet needs >1 value at very small resolution in test mode only.
            kind=random.choice(c['channels']);snr=draw_snr(c,len(x),device);l=random.choice(c['latent_uses'])
            if stage=='cvae' and l==0:l=random.choice([v for v in c['latent_uses'] if v>=c['min_latent_uses']])
            if opt:opt.zero_grad(set_to_none=True)
            loss=objective(m,x,y,a,stage,kind,snr,l)
            if not torch.isfinite(loss):raise FloatingPointError(f'{stage}: nonfinite loss')
            if opt:loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),c['clip']);opt.step()
            total+=float(loss.detach())*len(x);n+=len(x)
    return total/max(1,n)

def append_csv(path,row):
    exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if not exists:w.writeheader()
        w.writerow(row)

def train_system(c,ds,device,out,method):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m=System(c,method).to(device)
    tr=loader(ds['train'],c,True);va=loader(ds['val'],c);pr=loader(ds['prototypes'],c)
    m.kb.refresh(m.concepts,pr,device)
    for stage,epochs,params in [('semantic',c['semantic_epochs'],m.concepts.parameters),('index',c['index_epochs'],m.index.parameters),('cvae',c['cvae_epochs'],m.cvae.parameters),('joint',c['epochs'],m.parameters)]:
        opt=torch.optim.AdamW(params(),lr=c['learning_rate'],weight_decay=c['weight_decay']);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(1,epochs));best=math.inf;stale=0
        path=out/f'{stage}.pt'
        for ep in range(epochs):
            loss=train_epoch(m,tr,stage,device,opt)
            if stage in ('semantic','joint'):m.kb.refresh(m.concepts,pr,device)
            # Fixed validation channel/noise draws across epochs; preserve training RNG.
            py=random.getstate();random.seed(12345)
            with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
                torch.manual_seed(12345);vl=train_epoch(m,va,stage,device)
            random.setstate(py);sch.step()
            append_csv(out/'training.csv',dict(stage=stage,epoch=ep+1,train_loss=loss,val_loss=vl))
            if vl<best:best=vl;stale=0;torch.save(m.state_dict(),path)
            else:stale+=1
            if stale>=c['patience']:break
        if epochs:m.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    torch.save(m.state_dict(),out/'model.pt');return m.eval()

def train_evaluator(c,ds,device,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m=Concepts(c,evaluator=True).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay']);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['evaluator_epochs']);best=math.inf;stale=0
    for ep in range(c['evaluator_epochs']):
        values=[]
        for train,key in [(True,'eval_train'),(False,'eval_val')]:
            m.train(train);total=n=correct=0
            with torch.set_grad_enabled(train):
                for x,y,a in loader(ds[key],c,train):
                    x,y,a=x.to(device),y.to(device),a.to(device);_,r,logits,_=m(x);loss=attr_loss(r,a)+F.cross_entropy(logits,y)
                    if train:opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),c['clip']);opt.step()
                    total+=float(loss.detach())*len(y);n+=len(y);correct+=int((logits.argmax(1)==y).sum())
            values.extend([total/n,correct/n])
        sch.step();append_csv(out/'training.csv',dict(epoch=ep+1,train_loss=values[0],train_acc=values[1],val_loss=values[2],val_acc=values[3]))
        if values[2]<best:best=values[2];stale=0;torch.save(m.state_dict(),out/'model.pt')
        else:stale+=1
        if stale>=c['patience']:break
    m.load_state_dict(torch.load(out/'model.pt',map_location=device,weights_only=True));m.eval();m.requires_grad_(False);return m
