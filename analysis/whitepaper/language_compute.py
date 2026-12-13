"""Validation replay for attention-inclusive dense matrix FLOP estimates.
Run from the checkout using torch 2.6 and numpy. No optimizer, logger or training.
"""
from pathlib import Path as P
import json,hashlib,types,sys,argparse,time
import torch,numpy as np

sys.path.insert(0,str(P('code').resolve()))
pkg=types.ModuleType('more')
pkg.__path__=[str(P('code/more').resolve())]
sys.modules['more']=pkg
import flops_accounting as fa

def load(p):
    return json.loads(P(p).read_text(encoding='utf-8-sig'))

@torch.inference_mode()
def evaluate(r,blocks,dev):
    p=P('runs')/r['run_dir']
    c=load(p/'resolved_config.json')
    m=load(p/'metrics.json')
    assert m['best_val_loss']==m['val/task_loss']
    mc,dc=c['model'],c['data']
    model=fa.build(mc,dc,mc['max_depth'],False)
    model.load_state_dict(torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True))
    model.to(dev).eval()
    count=loss=slots=active=router=cap=0
    hist=[0]*8
    for x in blocks.split(48):
        x=x.to(dev)
        res=model(x,torch.ones_like(x,dtype=torch.bool))
        y=res[0][:,:-1].contiguous().view(-1,dc['vocab_size'])
        loss+=torch.nn.functional.cross_entropy(y,x[:,1:].reshape(-1),reduction='sum').item()
        count+=x.numel()
        stats=res[10]
        slots+=stats['attn_query_slots']
        active+=stats['expert_evaluations']
        executed=round(stats['attn_query_slots']/x.numel())
        hist[executed]+=1
        router+=x.numel() if mc.get('routing_persistence')=='per_token' else stats['dispatched']
        cap+=res[12]['forced_exits']
    D=mc['d_model']
    S=dc['seq_len']
    attn=slots*(8*D**2+4*S*D)
    hidden=active*(4*mc['ffn_mult']*D**2+2*D)
    routing=router*2*D*mc['num_experts']
    readout=count*2*D*(dc['vocab_size']+6)
    ce=loss/(len(blocks)*(S-1))
    assert abs(ce-m['val/task_loss'])<0.00005,(p,ce,m['val/task_loss'])
    assert hist[0]==0
    if mc['max_depth']>1:
        assert abs(cap/count-m['val/forced_exit_rate'])<0.0001
    print(p.name,'val',round(ce,6),'batches',hist,'MFLOPs',round((attn+hidden+routing+readout)/count/1e6,5),flush=True)
    return dict(run=p.name,seed=r['seed'],arm=r['architecture'],config_hash=c['provenance']['config_hash'],
                torch=str(torch.__version__),device=str(dev),batch_size=48,per_token_basis='all 256 input slots',
                val_loss=ce,delta=ce-m['val/task_loss'],total_tokens=count,exit_mean=active/count,
                batches_by_executed_steps=hist,attention_steps=slots/count,wasted_query_fraction=1-active/slots,
                attention=attn/count,ffn_plus_halt=hidden/count,router=routing/count,heads=readout/count,
                dense_matrix_flops_per_token=(attn+hidden+routing+readout)/count)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--wiki',type=P,default=P('data/lang/wikitext-103'))
    path=ap.parse_args().wiki/'val.npy'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==load('data/lang/wikitext-103/dataset_meta.json')['sha256']['val']
    blocks=torch.as_tensor(np.load(path).astype(np.int64))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    out=[]
    for r in load('results/language/results.json')['admitted_runs']:
        out.append(evaluate(r,blocks,device))
    assert len(out)==15
    P('analysis/whitepaper/language_compute.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
