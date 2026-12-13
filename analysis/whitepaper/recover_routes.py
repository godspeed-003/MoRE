"""Recover first-dispatch tables from the saved model weights and verified validation inputs.
Only the prefix through attention at step 1 is needed. Run from the MoRE root.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import torch
from torch import nn

P = Path
def read(p):
    return json.loads(P(p).read_text(encoding='utf-8-sig'))

def getdata(task, lang_dir):
    if task == 'language':
        m = read('data/lang/wikitext-103/dataset_meta.json')
        path = lang_dir / 'val.npy'
        lut_path = P('data/lang/wikitext-103/token_family.npy')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m['sha256']['val']
        assert hashlib.sha256(lut_path.read_bytes()).hexdigest() == m['token_family_sha256']
        x = np.load(path)
        return x, np.load(lut_path)[x], 6, m['dataset_version']
    meta = P('opdiff_v4/meta.json')
    m = read(meta)
    x, group = [np.load('opdiff_v4/val_' + f + '.npy') for f in ['x','group']]
    for k,v in [('x',x), ('group',group)]:
        assert hashlib.sha256(v.tobytes()).hexdigest() == m['content_sha256']['val'][k]
    with open('opdiff_v4/train_x.npy','rb') as f:
        fp = hashlib.sha256(meta.read_bytes()+b'|'+f.read(4*1024*1024)).hexdigest()[:12]
    return x, np.broadcast_to(group[:,None].astype(int)-1, x.shape), 7, 'opdiff-v4-fingerprint-'+fp

@torch.inference_mode()
def recover(p, x, y, E, version, device):
    cfg, m = read(p/'resolved_config.json'), read(p/'metrics.json')
    prov, mc = cfg['provenance'], cfg['model']
    assert prov['dataset_version'] == version and mc['num_experts'] == E
    assert mc['attention'] and mc['routing_mode']=='top1_sparse' and mc['router_noise']=='none'
    assert cfg['data']['seq_len']==x.shape[1]
    w = torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True)
    A = nn.MultiheadAttention(mc['d_model'],mc['n_heads'],batch_first=True)
    A.load_state_dict({k.removeprefix('blocks.0.attn.'):v for k,v in w.items() if k.startswith('blocks.0.attn.')})
    A = A.eval().to(device)
    norm = nn.LayerNorm(mc['d_model'])
    norm.load_state_dict({k.removeprefix('blocks.0.attn_norm.'):v for k,v in w.items() if k.startswith('blocks.0.attn_norm.')})
    norm = norm.eval().to(device)
    emb, pos, router = [w[k].to(device) for k in ('tok_embed.weight','pos_embed.weight','blocks.0.moe_block.router.weight')]
    mask = torch.ones((x.shape[1],x.shape[1]),dtype=torch.bool,device=device).triu(1)
    pred = []
    for chunk in torch.as_tensor(x.astype('int64')).split(48):
        h = emb[chunk.to(device)] + pos[None]
        z = norm(h+A(h,h,h,attn_mask=mask,need_weights=False)[0])
        pred.append(torch.nn.functional.linear(z,router).softmax(-1).argmax(-1).cpu().numpy())
    valid = y>=0
    cm = np.bincount(y[valid].astype(int)*E + np.concatenate(pred)[valid],minlength=E*E).reshape(E,E)
    best_is_last = m['best_val_loss']==m['val/task_loss']
    if best_is_last:
        perm = m['routing_permutation_invariant']['hungarian_assignment']
    else:
        import itertools
        perm = list(max(itertools.permutations(range(E)),key=lambda idx:cm[range(E),list(idx)].sum()))
    matched = cm[:,perm]
    raw = cm.trace()/cm.sum()
    hung = matched.trace()/cm.sum()
    reference = m['routing_permutation_invariant']
    error = max(abs(raw-reference['raw_accuracy']),abs(hung-reference['hungarian_accuracy']))
    print(p.name,'best=last',best_is_last,'max diff',error,'elapsed',round(time.time()-start,1),flush=True)
    return dict(task=cfg['task'],run=p.name,architecture=cfg['architecture'],seed=prov['seed'],
                best_is_last=best_is_last,counts=cm.tolist(),assignment=perm,
                raw=float(raw),matched=float(hung),error_vs_last=float(error),
                config_hash=prov['config_hash'],dataset_version=version,device=str(device),torch=str(torch.__version__))

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wiki',type=P,default=P('data/lang/wikitext-103'))
    args=parser.parse_args()
    start=time.time()
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device',device,flush=True)
    lang=read('results/language/results.json')
    op=read('results/opdiff/summary.json')
    out=P('analysis/whitepaper/routing_counts.json')
    results=[]
    for task in ['language','opdiff']:
        runs=([r['run_dir'] for r in lang['admitted_runs'] if r['architecture']!='mor'] if task=='language'
              else [s for a in ('moe','more') for s in op['arms'][a]['runs']])
        x,y,e,id_=getdata(task,args.wiki)
        for run in runs:
            results.append(recover(P('runs')/run,x,y,e,id_,device))
            out.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    assert len(results)==20
