import math
import torch
from torch.nn import functional as F
from semcom.config import load_config,ROOT,seed_all
from semcom.channels import pack,unpack,normalize,channel,cn
from semcom.data import make_data,loader
from semcom.models import System,Concepts
from semcom.training import objective
from semcom.evaluation import harmonic

def tiny():return load_config(ROOT/'configs/test.yaml')

def test_paper_values():
    c=load_config();assert c['attributes']==312 and c['latent_dim']==480 and c['max_ids']==256
    assert c['seeds']==[7,19,31,43,55]
    assert [49152//(c['index_uses']+l) for l in c['latent_uses']]==[3072,768,384,192]
    assert c['min_latent_uses']==48 and c['epochs']==200 and c['batch_size']==64

def test_channel_and_power():
    seed_all(3);z=torch.randn(4096,32);u=pack(z);assert torch.equal(unpack(u),z)
    u=normalize(u);assert abs(u.abs().square().mean().item()-1)<1e-6
    for kind in ('awgn','rayleigh','rician'):
        y,h=channel(u,kind,10);assert y.shape==u.shape and h.shape==(4096,1)
        assert abs((y-h*u).abs().square().mean().item()-.1)<.005
        assert abs(h.abs().square().mean().item()-1)<.08
    _,h=channel(u,'awgn',10,csi_var=.1);assert abs((h-1).abs().square().mean().item()-.1)<.01

def test_disjoint_splits_and_adaptation():
    c=tiny();ds,s=make_data(c,None,True);assert not set(s['train'])&set(s['val']);assert not set(s['eval_train'])&set(s['test']+s['unseen_test']);assert set(s['support1'])<=set(s['support5']);assert not set(s['support5'])&set(s['unseen_test'])
    m=System(c);dev=torch.device('cpu');m.kb.refresh(m.concepts,loader(ds['prototypes'],c),dev);assert int(m.kb.active.sum())==4
    m.kb.refresh(m.concepts,loader(ds['support5'],c),dev,True);assert int(m.kb.active.sum())==6
    k=m.kb.k[:6];assert torch.allclose(m.kb.costs(torch.arange(6))[:,:6].diag(),torch.zeros(6),atol=1e-6)

def test_stages_and_gradients():
    c=tiny();ds,_=make_data(c,None,True);m=System(c);m.kb.refresh(m.concepts,loader(ds['prototypes'],c),torch.device('cpu'));x,y,a=next(iter(loader(ds['train'],c)));snr=torch.full((len(x),),10.)
    for stage in ('semantic','index','cvae','joint'):
        m.zero_grad();loss=objective(m,x,y,a,stage,'rayleigh',snr,4);assert torch.isfinite(loss);loss.backward();assert any(p.grad is not None for p in m.parameters())
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

def test_inference_modes_and_index_only():
    c=tiny();ds,_=make_data(c,None,True);m=System(c).eval();m.kb.refresh(m.concepts,loader(ds['prototypes'],c),torch.device('cpu'));x,_,_=next(iter(loader(ds['test'],c)))
    for l in c['latent_uses']:
        o=m.infer(x,l,'awgn',10);assert o['image'].shape==x.shape;assert set(o['mode'].tolist())<={0,1,2}
        if l==0:assert not (o['mode']==1).any()
    m.c['tau_open']=2.;assert (m.infer(x,4,'awgn',10)['mode']==0).all()
    assert abs(harmonic(75,52)-61.41732283464567)<1e-9

def test_paper_shape():
    c=load_config();m=System(c).eval();m.kb.k[:150]=torch.rand(150,312);m.kb.e[:150]=torch.rand(150,312);m.kb.active[:150]=True
    x=torch.rand(2,3,128,128)
    o=m.infer(x,112,'rician',10);assert o['image'].shape==x.shape and o['maps'].shape[1]==312
    assert o['logits'].shape==(2,256)

def test_literal_squared_norm_and_csi_pairing():
    from semcom.training import squared_distance
    c=load_config();x=torch.ones(3,2,4);y=torch.zeros_like(x)
    assert torch.equal(squared_distance(x,y,c),torch.full((3,),8.))
    u=torch.ones(12,4,dtype=torch.complex64)
    g1=torch.Generator().manual_seed(1);g2=torch.Generator().manual_seed(1)
    for _ in range(3):
        y1,h1=channel(u,'rayleigh',10,csi_var=0,g=g1)
        y2,h2=channel(u,'rayleigh',10,csi_var=.1,g=g2)
        assert torch.equal(y1,y2) and not torch.equal(h1,h2)

def test_cub_format_loader(tmp_path):
    from PIL import Image
    import numpy as np
    c=tiny();root=tmp_path/'CUB_200_2011';(root/'images').mkdir(parents=True);(root/'attributes').mkdir()
    paths=[];labels=[];split=[];attrs=[]
    for i in range(1,73):
        y=(i-1)//12+1;name=f'{i:04d}.jpg'
        Image.fromarray(np.full((40,40,3),i%255,dtype=np.uint8)).save(root/'images'/name)
        paths.append(f'{i} {name}');labels.append(f'{i} {y}');split.append(f'{i} {int((i-1)%12<8)}')
        attrs.extend(f'{i} {j} {int(j==1 or (i+j)%2==0)} 4 0.1' for j in range(1,13))
    for file,lines in [('images.txt',paths),('image_class_labels.txt',labels),('train_test_split.txt',split),('attributes/image_attribute_labels.txt',attrs)]:
        (root/file).write_text('\n'.join(lines))
    ds,s=make_data(c,root);x,y,a=ds['train'][0];assert x.shape==(3,32,32) and a.shape==(12,)
    assert len(s['support5'])==10 and len(s['support1'])==2
    assert not set(s['eval_train'])&set(s['test']+s['unseen_test'])
