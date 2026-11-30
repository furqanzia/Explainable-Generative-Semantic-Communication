import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18,resnet34,ResNet18_Weights
from .channels import pack,unpack,normalize,channel

def mlp(inp,hidden,out):return nn.Sequential(nn.Linear(inp,hidden),nn.GELU(),nn.Linear(hidden,out))
def cosine_matrix(x,y):return F.normalize(x,dim=-1)@F.normalize(y,dim=-1).T

class Concepts(nn.Module):
    def __init__(self,c,evaluator=False):
        super().__init__();d=c['attributes'];n=c['source_classes']+(c['unseen_classes'] if evaluator else 0)
        if c['backbone']=='tiny':
            self.features=nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU());dim=32
        else:
            net=resnet34(weights=None) if evaluator else resnet18(weights=ResNet18_Weights.DEFAULT if c['pretrained'] else None)
            self.features=nn.Sequential(*list(net.children())[:-2]);dim=512
        self.projection=nn.Linear(dim,d);self.concept=nn.Conv2d(dim,d,1);self.classifier=nn.Linear(d,n)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):
        f=self.features((x-self.mean)/self.std);s=self.projection(f.mean((2,3)));maps=self.concept(f);r=maps.mean((2,3)).sigmoid()
        return s,r,self.classifier(s),maps

class Knowledge(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;m,d=c['max_ids'],c['attributes'];self.register_buffer('k',torch.zeros(m,d));self.register_buffer('e',torch.zeros(m,d));self.register_buffer('active',torch.zeros(m,dtype=torch.bool))
        # CUB labels map one-to-one to reserved identifiers, zero-based in code.
    @torch.no_grad()
    def refresh(self,model,loader,device,adapt=False):
        was=model.training;model.eval();ks=torch.zeros_like(self.k);es=torch.zeros_like(self.e);count=torch.zeros(len(self.k),device=device)
        for x,y,a in loader:
            x,y,a=x.to(device),y.to(device),a.to(device);_,r,_,_=model(x)
            ks.index_add_(0,y,a);es.index_add_(0,y,r);count.index_add_(0,y,torch.ones_like(y,dtype=count.dtype))
        for i in torch.where(count>0)[0].tolist():
            k,e=ks[i]/count[i],es[i]/count[i]
            if adapt and self.active[i]:
                self.k[i].lerp_(k,self.c['mu_k']);self.e[i].lerp_(e,self.c['mu_e'])
            else:self.k[i]=k;self.e[i]=e
            self.active[i]=True
        model.train(was)
    def align(self,s,r,weight):
        score=cosine_matrix(s,self.k)+weight*cosine_matrix(r,self.e)
        score=score.masked_fill(~self.active[None,:],-torch.inf)
        pi=(score/self.c['tau']).softmax(1);return score,pi@self.k
    def costs(self,v):
        cost=(1-cosine_matrix(self.k[v],self.k)).clamp(0,2)*self.active[None,:]
        # Mathematically the diagonal is zero even for a degenerate prototype.
        return cost.scatter(1,v[:,None],0.)

class IndexCodec(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;m,l=c['max_ids'],c['index_uses'];self.code=nn.Embedding(m,2*l);self.decoder=mlp(4*l+2,256,m)
    def forward(self,v,kind,snr,csi=0.,g=None):
        # Normalize whole codebook, so power is independent of batch label mix.
        book=normalize(pack(self.code.weight),self.c['power']);u=book[v]
        y,h=channel(u,kind,snr,self.c['rician_k_db'],csi,g)
        # Coherent equalization from estimated CSI only.
        eq=y*h.conj()/(h.abs().square()+1e-3)
        return self.decoder(torch.cat([unpack(y),unpack(eq),unpack(h)],1))

class ImageEncoder(nn.Module):
    def __init__(self,c,out,cond=0):
        super().__init__();w=c['width'];self.net=nn.Sequential(nn.Conv2d(3,w,4,2,1),nn.GELU(),nn.Conv2d(w,2*w,4,2,1),nn.GELU(),nn.Conv2d(2*w,4*w,4,2,1),nn.GELU(),nn.Conv2d(4*w,4*w,4,2,1),nn.GELU());n=c['image_size']//16;self.fc=mlp(4*w*n*n+cond,512,out)
    def forward(self,x,k=None):
        f=self.net(x).flatten(1);return self.fc(f if k is None else torch.cat([f,k],1))

class ImageDecoder(nn.Module):
    def __init__(self,c,inp):
        super().__init__();w=c['width'];self.n=c['image_size']//16;self.w=w;self.fc=mlp(inp,512,4*w*self.n*self.n);self.net=nn.Sequential(nn.ConvTranspose2d(4*w,4*w,4,2,1),nn.GELU(),nn.ConvTranspose2d(4*w,2*w,4,2,1),nn.GELU(),nn.ConvTranspose2d(2*w,w,4,2,1),nn.GELU(),nn.ConvTranspose2d(w,3,4,2,1),nn.Sigmoid())
    def forward(self,z):return self.net(self.fc(z).reshape(len(z),4*self.w,self.n,self.n))

class CVAE(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;d,z=c['attributes'],c['latent_dim'];self.encoder=ImageEncoder(c,2*z,d);self.decoder=ImageDecoder(c,z+d);self.recover=mlp(2*z+3,512,z)
    def encode(self,x,k):
        mu,lv=self.encoder(x,k).chunk(2,1);lv=lv.clamp(-12,8);return mu+torch.randn_like(mu)*torch.exp(.5*lv),mu,lv
    def decode(self,z,k):return self.decoder(torch.cat([z,k],1))
    def transmit(self,z,l,kind,snr,csi=0.,g=None):
        if l==0:return torch.zeros_like(z)
        u=normalize(pack(z[:,:2*l]),self.c['power']);y,h=channel(u,kind,snr,self.c['rician_k_db'],csi,g)
        padded=F.pad(unpack(y),(0,z.shape[1]-2*l));ratio=torch.full((len(z),1),2*l/z.shape[1],device=z.device)
        eq=y*h.conj()/(h.abs().square()+1e-3);equalized=F.pad(unpack(eq),(0,z.shape[1]-2*l))
        recovered=self.recover(torch.cat([padded,equalized,unpack(h),ratio],1));return torch.cat([recovered[:,:2*l],torch.zeros_like(recovered[:,2*l:])],1)

class System(nn.Module):
    def __init__(self,c,method='proposed'):
        super().__init__();self.c=c;self.method=method;self.concepts=Concepts(c);self.kb=Knowledge(c);self.index=IndexCodec(c);self.cvae=CVAE(c)
    @property
    def weight(self):return 0. if self.method in ('semantic_only','skb_reference') else self.c['lambda_e']
    def protection(self,logits,v):
        active=self.kb.active[v];soft=(logits.softmax(1)*self.kb.costs(v)).sum(1)*active
        w=0. if self.method in ('no_semantic_cost','skb_reference') else self.c['lambda_sidx'];return F.cross_entropy(logits,v)+w*soft.mean()
    @torch.no_grad()
    def infer(self,x,l,kind,snr,csi=0.,g_index=None,g_latent=None):
        s,r,_,maps=self.concepts(x);scores,_=self.kb.align(s,r,self.weight);a,v=scores.max(1);tx=a>=self.c['tau_open'];v=self.concepts.classifier(s).argmax(1) if self.method=='skb_reference' else v;logits=self.index(v,kind,snr,csi,g_index);conf,vh=logits.softmax(1).max(1)
        valid=tx & self.kb.active[vh] & (conf>=self.c['tau_v']);valid=tx & self.kb.active[vh] if self.method in ('no_reliability','skb_reference') else valid;k=self.kb.k[vh];z,_,_=self.cvae.encode(x,self.kb.k[v]);gen=self.cvae.decode(torch.randn_like(z),k)
        rec=gen;gam=torch.full_like(conf,float('nan'));use=torch.zeros_like(valid)
        if l>=self.c['min_latent_uses']:
            rec=self.cvae.decode(self.cvae.transmit(z,l,kind,snr,csi,g_latent),k);sr,_,_,_=self.concepts(rec);gam=F.cosine_similarity(sr,k);use=valid & (gam>=self.c['tau_z'])
            if self.method in ('no_reliability','skb_reference'):use=valid
        out=torch.where(use[:,None,None,None],rec,gen);_,rh,_,hm=self.concepts(out)
        mode=torch.where(valid,torch.where(use,1,2),0)
        return dict(image=out,mode=mode,v=v,vhat=vh,tx=tx,confidence=conf,alignment=a,latent_reliability=gam,explanation=F.cosine_similarity(r,rh),prototype_explanation=F.cosine_similarity(rh,self.kb.e[vh]),maps=maps,recovered_maps=hm,logits=logits)
