from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms as T

class CUB(Dataset):
    def __init__(self, root, size, ids, records, train=False):
        self.root, self.ids, self.records = root, list(ids), records
        self.transform = T.Compose(([T.Resize((size+8,size+8)),T.RandomCrop(size),T.RandomHorizontalFlip()] if train else [T.Resize((size,size))])+[T.ToTensor()])
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        path,y,a,_ = self.records[self.ids[i]]
        with Image.open(self.root/'images'/path) as im: x=self.transform(im.convert('RGB'))
        return x,y,torch.from_numpy(a.copy())

class Tiny(Dataset):
    def __init__(self, ids, records, size): self.ids,self.records,self.size=list(ids),records,size
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        j=self.ids[i]; _,y,a,_=self.records[j]
        g=torch.Generator().manual_seed(j+1024)
        x=torch.rand(3,self.size,self.size,generator=g)*0.22
        x[y%3]+=0.45; x[:,(y*3)%self.size:((y*3)%self.size)+3,:]+=0.15
        return x.clamp(0,1),y,torch.from_numpy(a.copy())

def records_cub(root,c):
    root=Path(root)
    if (root/'CUB_200_2011').is_dir(): root=root/'CUB_200_2011'
    def read(name): return {int(s.split(maxsplit=1)[0]):s.split(maxsplit=1)[1] for s in (root/name).read_text().splitlines() if s.strip()}
    paths=read('images.txt'); ys=read('image_class_labels.txt'); tr=read('train_test_split.txt')
    attrs={i:np.zeros(c['attributes'],np.float32) for i in paths}
    attrpath=root/'attributes/image_attribute_labels.txt'
    if not attrpath.exists(): raise FileNotFoundError(attrpath)
    seen=set()
    for line in attrpath.read_text().splitlines():
        vals=line.split()
        if len(vals)<3: continue
        try: i,j,v=map(int,vals[:3])
        except ValueError: continue
        if i in attrs and 1<=j<=c['attributes'] and v in (0,1): attrs[i][j-1]=v;seen.add((i,j))
    if len(seen)!=len(paths)*c['attributes']: raise ValueError(f'Incomplete CUB annotations: {len(seen)} / {len(paths)*c["attributes"]}')
    return root,{i:(p,int(ys[i])-1,attrs[i],int(tr[i])) for i,p in paths.items()}

def make_data(c,root,synthetic=False):
    n=c['source_classes']+c['unseen_classes']; rng=np.random.default_rng(c['split_seed'])
    if synthetic:
        records={}; j=1
        for y in range(n):
            a=rng.integers(0,2,c['attributes']).astype(np.float32); a[0]=1
            for i in range(12): records[j]=('',y,a.copy(),int(i<8));j+=1
    else: root,records=records_cub(root,c)
    # Fixed class partition; original exact class IDs not given in the article.
    labels=sorted({r[1] for r in records.values()}); assert len(labels)==n
    source=labels[:c['source_classes']]; unseen=labels[c['source_classes']:]
    train=[]; val=[]; test=[]; ut=[]; eval_train=[]; eval_val=[]; s1=[]; s5=[]
    for y in labels:
        tr=[i for i,r in records.items() if r[1]==y and r[3]==1]; te=[i for i,r in records.items() if r[1]==y and r[3]==0];rng.shuffle(tr)
        nv=max(1,round(len(tr)*c['validation_fraction'])); va,remaining=tr[:nv],tr[nv:]
        if len(remaining)<5 or not te: raise ValueError('Insufficient samples for disjoint support/test')
        eval_train+=remaining;eval_val+=va
        if y in source: train+=remaining;val+=va;test+=te
        else: s1+=remaining[:1];s5+=remaining[:5];ut+=te
    split={'train':train,'val':val,'test':test,'unseen_test':ut,'support1':s1,'support5':s5,'eval_train':eval_train,'eval_val':eval_val}
    def build(ids,aug=False): return Tiny(ids,records,c['image_size']) if synthetic else CUB(root,c['image_size'],ids,records,aug)
    ds={k:build(ids,k in ('train','eval_train')) for k,ids in split.items()}; ds['prototypes']=build(train)
    return ds,split

def loader(ds,c,shuffle=False):
    return DataLoader(ds,batch_size=c['batch_size'],shuffle=shuffle,num_workers=c['workers'],pin_memory=torch.cuda.is_available())
