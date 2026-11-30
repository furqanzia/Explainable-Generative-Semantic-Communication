"""Metrics and experiments for Figs. 2–6 and Tables III–IV."""
import copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,roc_curve
from skimage.metrics import structural_similarity
from torchvision.utils import save_image
from .data import loader
from .models import System
from .config import seed_all

def harmonic(a,b):return 2*a*b/(a+b) if a+b else 0.
def avg(vals):return float(np.mean(vals)) if len(vals) else float('nan')

@torch.no_grad()
def evaluate(m,ev,ds,c,device,kind,snr,l,csi=0.,seed=7,lpips_model=None,quality=False,example_path=None,metric_k=None):
    seed_all(seed+100000);m.eval();ev.eval();gi=torch.Generator(device=device).manual_seed(seed+500);gl=torch.Generator(device=device).manual_seed(seed+600)
    n=correct=decoded=tx=idx_correct=active_dec=idx_error_active=0;counts=np.zeros(3,dtype=int);v_soft=[];v_hard=[];v_wrong=[];inactive=0;idx_correct_active=0;sem=[];exp=[];pexp=[];psnr=[];ssim=[];lp=[];saved=False
    for x,y,a in loader(ds,c):
        x,y,a=x.to(device),y.to(device),a.to(device);o=m.infer(x,l,kind,snr,csi,gi,gl);valid=o['mode']!=0;n+=len(y);tx+=int(o['tx'].sum());counts+=torch.bincount(o['mode'],minlength=3).cpu().numpy();_,r,logits,_=ev(o['image']);correct+=int(((logits.argmax(1)==y)&valid).sum())
        k=metric_k[y] if metric_k is not None else a
        sem.extend(F.cosine_similarity(r,k)[valid].cpu().tolist())
        if 'v' in o:
            v,vh=o['v'],o['vhat'];sent=o['tx'];idx_correct+=int(((v==vh)&sent).sum());decoded+=int(((vh==y)&valid).sum());active=sent&m.kb.active[vh];active_dec+=int(active.sum());inactive+=int((sent&~m.kb.active[vh]).sum());idx_correct_active+=int((active&(v==vh)).sum());wrong=active&(v!=vh);idx_error_active+=int(wrong.sum());cost=(1-F.cosine_similarity(m.kb.k[v],m.kb.k[vh])).clamp(0,2);cost=torch.where(v==vh,0.,cost)
            v_hard.extend(cost[active].cpu().tolist());v_wrong.extend(cost[wrong].cpu().tolist());v_soft.extend((o['logits'].softmax(1)*m.kb.costs(v)).sum(1)[sent].cpu().tolist());exp.extend(o['explanation'][valid].cpu().tolist());pexp.extend(o['prototype_explanation'][valid].cpu().tolist())
        if quality and valid.any():
            xx,yy=x[valid],o['image'][valid];mse=(xx-yy).flatten(1).square().mean(1);psnr.extend((-10*mse.clamp_min(1e-12).log10()).cpu().tolist())
            for im1,im2 in zip(xx.permute(0,2,3,1).cpu().numpy(),yy.permute(0,2,3,1).cpu().numpy()):ssim.append(structural_similarity(im1,im2,data_range=1.,channel_axis=2))
            if lpips_model is not None:lp.extend(lpips_model(xx*2-1,yy*2-1).flatten().cpu().tolist())
            if example_path and not saved:
                p=Path(example_path);p.parent.mkdir(parents=True,exist_ok=True);save_image(torch.cat([xx[:6],yy[:6]]),p,nrow=min(6,len(xx)));saved=True
                if 'maps' in o:
                    ix=torch.where(valid)[0][:6];aidx=o['maps'][ix].mean((2,3)).argmax(1);mm=o['maps'][ix,aidx].sigmoid()[:,None];rr=o['recovered_maps'][ix,aidx].sigmoid()[:,None];save_image(torch.cat([mm,rr]),p.with_name(p.stem+'_concept_maps.png'),nrow=len(ix))
    if active_dec and m.kb.k[m.kb.active].min()>=0:
        # For nonnegative prototypes, correct active decodes cost zero and errors cost <=1.
        assert sum(v_hard)<=idx_error_active+1e-4*active_dec, 'Hard distortion bound violated'
    return dict(n=n,accuracy=100*correct/n,semantic_similarity=avg(sem),explanation_similarity=avg(exp),prototype_explanation=avg(pexp),index_accuracy=100*idx_correct/tx if tx and isinstance(m,System) else float('nan'),decoded_class_accuracy=100*decoded/n if isinstance(m,System) else float('nan'),index_distortion_active=avg(v_hard),index_distortion_errors=avg(v_wrong),index_distortion_soft=avg(v_soft),active_decoded=active_dec,index_error_active=idx_error_active,index_inactive_decoded=inactive,index_accuracy_active=100*idx_correct_active/active_dec if active_dec else float('nan'),index_distortion_upper_bound=idx_error_active/active_dec if active_dec else float('nan'),tx_count=tx,tx_reject=100*(n-tx)/n,rec=100*counts[1]/n,gen=100*counts[2]/n,fallback=100*counts[0]/n,coverage=100*(counts[1]+counts[2])/n,psnr=avg(psnr),ssim=avg(ssim),lpips=avg(lp))

@torch.no_grad()
def open_set(m,ds,c,device):
    scores=[];labels=[];m.eval()
    for unknown,key in [(0,'test'),(1,'unseen_test')]:
        for x,_,_ in loader(ds[key],c):
            s,r,_,_=m.concepts(x.to(device));a,_=m.kb.align(s,r,m.weight);v=a.max(1).values.cpu().numpy();scores.extend(-v);labels.extend([unknown]*len(v))
    labels=np.array(labels);scores=np.array(scores);fpr,tpr,th=roc_curve(labels,scores);reject=scores>-c['tau_open'];return dict(auroc=roc_auc_score(labels,scores),known_accept=float((~reject[labels==0]).mean()),unknown_reject=float(reject[labels==1].mean())),list(zip(fpr,tpr,th))

@torch.no_grad()
def validation_threshold(m,ds,c,device):
    known=[];unknown=[];m.eval()
    for x,y,_ in loader(ds['val'],c):
        s,r,_,_=m.concepts(x.to(device));score,_=m.kb.align(s,r,m.weight);known.extend(score.max(1).values.cpu().tolist());score[torch.arange(len(y),device=device),y.to(device)]=-torch.inf;unknown.extend(score.max(1).values.cpu().tolist())
    return dict(tau_open=c['tau_open'],known_accept=float(np.mean(np.array(known)>=c['tau_open'])),pseudo_unknown_reject=float(np.mean(np.array(unknown)<c['tau_open'])))

@torch.no_grad()
def clean_eval(ev,ds,c,device):
    n=correct=0
    for x,y,_ in loader(ds,c):
        _,_,logits,_=ev(x.to(device));correct+=int((logits.argmax(1).cpu()==y).sum());n+=len(y)
    return 100*correct/n

def experiment_rows(m,ev,ds,c,device,seed,method,out,lpips_model=None,quick=False,metric_k=None):
    rows=[];roc=[];base_l=112 if 112 in c['latent_uses'] else max(c['latent_uses'])
    def run(experiment,kind,snr,l,csi=0.,dataset='test',model=m,quality=False,shot=0,ex=None):
        k=model.kb.k if shot and isinstance(model,System) else metric_k
        row=evaluate(model,ev,ds[dataset],c,device,kind,snr,l,csi,seed,lpips_model,quality,ex,k)
        row.update(seed=seed,method=method,experiment=experiment,channel=kind,snr=snr,latent_uses=l,total_uses=l+c['index_uses'],beta=(l+c['index_uses'])/(3*c['image_size']**2),csi_variance=csi,dataset=dataset,shot=shot);rows.append(row);return row
    full=method in ('proposed','semantic_only','deepjscc_reference','cvae_reference','ldm_reference','skb_reference')
    if full:
        for kind in (['rayleigh'] if quick else c['channels']):
            for snr in ([0,10] if quick else c['test_snr']):run('snr',kind,snr,base_l)
        for l in c['latent_uses']:run('budget','rayleigh',10,l)
        run('quality','rayleigh',10,max(c['latent_uses']),quality=True,ex=out/'examples.png')
    if method in ('proposed','semantic_only','no_explanation_loss','no_semantic_cost','no_reliability'):run('ablation','rayleigh',10,base_l)
    if method in ('proposed','no_semantic_cost'):
        for snr in ([0,10] if quick else c['test_snr']):run('index','rayleigh',snr,base_l)
    if method in ('proposed','semantic_only'):
        summary,rr=open_set(m,ds,c,device);rows.append(dict(seed=seed,method=method,experiment='open_set',**summary));roc=[dict(seed=seed,method=method,fpr=a,tpr=b,threshold=t) for a,b,t in rr]
        rows.append(dict(seed=seed,method=method,experiment='threshold_audit',**validation_threshold(m,ds,c,device)))
    if method=='proposed':
        for var in c['csi_variances']:run('csi','rayleigh',10,base_l,var)
        for snr in ([0,10] if quick else c['test_snr']):run('mode','rayleigh',snr,base_l)
        for shot in (1,5):
            adapted=copy.deepcopy(m);adapted.kb.refresh(adapted.concepts,loader(ds[f'support{shot}'],c),device,True)
            a=run('adapt','rayleigh',10,base_l,dataset='test',model=adapted,shot=shot);b=run('adapt','rayleigh',10,base_l,dataset='unseen_test',model=adapted,shot=shot)
            rows.append(dict(seed=seed,method=method,experiment='adapt_harmonic',shot=shot,seen=a['accuracy'],unseen=b['accuracy'],harmonic=harmonic(a['accuracy'],b['accuracy']),seen_index=a['decoded_class_accuracy'],unseen_index=b['decoded_class_accuracy'],harmonic_index=harmonic(a['decoded_class_accuracy'],b['decoded_class_accuracy'])))
    return rows,roc
