from pathlib import Path
import sys,tempfile,subprocess
import pandas as pd

def main():
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable,'-m','semcom.cli','--config','configs/test.yaml','--synthetic','--quick','--skip-lpips','--device','cpu','--threads','2','--out',tmp],cwd=root,check=True)
        p=Path(tmp);d=pd.read_csv(p/'results.csv');assert d.method.nunique()==10
        assert set(['snr','budget','index','open_set','csi','mode','adapt_harmonic','quality','ablation'])<=set(d.experiment)
        for name in ['summary.csv','table3.csv','table4.csv','roc.csv','manifest.json','split.json','figures/fig6_adaptation.png']:
            assert (p/name).exists(),name
        rows=d[d.experiment=='mode'];assert ((rows.rec+rows.gen+rows.fallback-100).abs()<1e-6).all()
        print('Integration assertions passed.')
if __name__=='__main__':main()
