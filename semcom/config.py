from pathlib import Path
import yaml
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

def load_config(path=None):
    c = yaml.safe_load((ROOT/'configs/paper.yaml').read_text())
    if path: c.update(yaml.safe_load(Path(path).read_text()))
    assert c['source_classes'] + c['unseen_classes'] <= c['max_ids']
    assert max(c['latent_uses'])*2 <= c['latent_dim']
    assert c['image_size'] % 16 == 0
    assert c['min_latent_uses'] in c['latent_uses']
    assert c['distance_reduction'] in ('sum','mean')
    assert c['attributes']>0 and c['power']>0 and c['tau']>0
    assert 0 in c['latent_uses'] and c['index_uses']>0
    return c

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
