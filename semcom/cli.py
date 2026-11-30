import argparse,json,platform,sys
from pathlib import Path
import pandas as pd
import torch
from .config import load_config,seed_all
from .data import make_data,loader
from .training import train_system,train_evaluator
from .models import System,Concepts
from .baselines import Reference,train_reference
from .evaluation import experiment_rows,clean_eval
from .report import report
METHODS=['proposed','semantic_only','no_explanation_loss','no_semantic_cost','no_reliability','deepjscc_reference','cvae_reference','ldm_reference','skb_reference']

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/paper.yaml');p.add_argument('--data',default='data/CUB_200_2011');p.add_argument('--out',default='runs/paper');p.add_argument('--device',default='auto');p.add_argument('--seeds',nargs='+',type=int);p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);p.add_argument('--synthetic',action='store_true');p.add_argument('--quick',action='store_true');p.add_argument('--skip-lpips',action='store_true');p.add_argument('--evaluate-only',action='store_true');p.add_argument('--threads',type=int,default=4);args=p.parse_args()
    c=load_config(args.config);torch.set_num_threads(args.threads);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if args.synthetic and c['backbone']!='tiny':p.error('Use configs/test.yaml for synthetic integration tests')
    if not args.evaluate_only and (out/'manifest.json').exists():p.error('Output directory already contains a run; choose a new --out or --evaluate-only')
    ds,split=make_data(c,args.data,args.synthetic);seeds=args.seeds or c['seeds'];manifest=dict(config=c,seeds=seeds,methods=args.methods,synthetic=args.synthetic,quick=args.quick,torch=torch.__version__,python=sys.version,device=str(device),platform=platform.platform(),lpips=not args.skip_lpips)
    if args.evaluate_only:
        old=json.loads((out/'manifest.json').read_text());assert old['config']==c and old['synthetic']==args.synthetic,'Checkpoint/config mismatch';assert json.loads((out/'split.json').read_text())==split,'Dataset split mismatch'
    else:(out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'split.json').write_text(json.dumps(split,indent=2))
    metric_k=torch.zeros(c['max_ids'],c['attributes'],device=device);counts=torch.zeros(c['max_ids'],device=device)
    for _,y,a in loader(ds['prototypes'],c):
        y,a=y.to(device),a.to(device);metric_k.index_add_(0,y,a);counts.index_add_(0,y,torch.ones_like(y,dtype=counts.dtype))
    metric_k/=counts.clamp_min(1)[:,None]
    lp=None
    if not args.skip_lpips:
        import lpips
        lp=lpips.LPIPS(net='alex').to(device).eval()
    rows=[];rocs=[]
    for seed in seeds:
        seed_all(seed);base=out/f'seed_{seed}';ep=base/'evaluator'
        if args.evaluate_only:
            ev=Concepts(c,evaluator=True).to(device);ev.load_state_dict(torch.load(ep/'model.pt',map_location=device,weights_only=True));ev.eval().requires_grad_(False)
        else:ev=train_evaluator(c,ds,device,ep)
        for key in ('test','unseen_test'):rows.append(dict(seed=seed,method='clean_evaluator',experiment='clean',dataset=key,accuracy=clean_eval(ev,ds[key],c,device)))
        for method in args.methods:
            seed_all(seed);mp=base/method;print(f'seed={seed} method={method}',flush=True)
            ref=method in ('deepjscc_reference','cvae_reference','ldm_reference')
            if args.evaluate_only:
                m=(Reference(c,method) if ref else System(c,method)).to(device);m.load_state_dict(torch.load(mp/'model.pt',map_location=device,weights_only=True));m.eval()
            else:m=train_reference(c,ds,device,mp,method) if ref else train_system(c,ds,device,mp,method)
            rr,roc=experiment_rows(m,ev,ds,c,device,seed,method,mp,lp,args.quick,metric_k);rows+=rr;rocs+=roc
            pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
            if rocs:pd.DataFrame(rocs).to_csv(out/'roc.csv',index=False)
            del m
        del ev
    report(out);print(f'Results: {out.resolve()}',flush=True)
if __name__=='__main__':main()
