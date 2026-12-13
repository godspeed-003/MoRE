"""Build the numerical supplement from git and saved evidence. Run from MoRE root."""
import csv, hashlib, itertools, json, math, statistics as st, subprocess
from collections import Counter,defaultdict
from pathlib import Path as P

base=P('analysis/whitepaper')
out=P('output/pdf')
out.mkdir(parents=True,exist_ok=True)
def raw(p,rev=None):
    if rev:
        return subprocess.check_output(['git','show',rev+':'+P(p).as_posix()]).decode('utf-8-sig')
    return P(p).read_text(encoding='utf-8-sig')
def load(p,rev=None):
    return json.loads(raw(p,rev))
def write(fn,rows):
    with (base/fn).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def num(x):
    return type(x) in (float,int) and math.isfinite(x)
def mean(seq):return st.mean(seq)
def sd(seq):return st.stdev(seq)
def exact(a,b):
    obs=abs(mean(a)-mean(b))
    z=a+b
    return sum(abs(sum(x)/len(a)-(sum(z)-sum(x))/len(b))>=obs-1e-10 for x in itertools.combinations(z,len(a)))/math.comb(len(z),len(a))
def digest(cfg):
    return hashlib.sha256(json.dumps({k:v for k,v in cfg.items() if k not in ('logging','provenance')},sort_keys=True,separators=(',',':')).encode()).hexdigest()
A=['moe','mor','more']
N=dict(zip(A,['MoE','MoR','MoRE']))
L,O,PIL='language','opdiff','pilot'
T=[L,O,PIL]
V='val/task_loss'
D=defaultdict(dict)
ep=defaultdict(list)
sources=[]
pr=[]
configs=defaultdict(set)
work=P('results')
lang=load(work/'language/results.json')
od=load(work/'opdiff/summary.json')
pilot=load('results/results.json','f75c4f7')
oc=load(work/'opdiff/depth_control.json')['runs']
cost=load(base/'language_compute.json')
cnt=load(base/'routing_counts.json')
ctrl=load(work/'language/ood_pile_capped.json')
sub=load(work/'language/subset_sweep.json')
sv=load(work/'language/depth_control_langsub.json')['runs']
lc=[load(work/('language/stratified_val_d%d.json'%k)) for k in range(1,8)]
meta=load('opdiff_v4/meta.json')
x=P('opdiff_v4/val_x.npy').read_bytes()
ix=10+int.from_bytes(x[8:10],'little')
x=x[ix:]
assert hashlib.sha256(x).hexdigest()==meta['content_sha256']['val']['x']
codes={v:k for k,v in meta['op_tokens'].items()}
C=Counter()
for i in range(0,len(x),24):
    op=codes[x[i]]
    if op=='F':op+=str(sum((x[i+j+1]-3)<<(4-j) for j in range(5)))
    C[op]+=1
assert sum(C.values())==112000
pos=load('data/lang/wikitext-103/dataset_meta.json')['family_labels']
def lookup(rows,r,key='run'):
    ok=[v for v in rows if v[key]==r]
    assert len(ok)==1
    return ok[0]
def extract(t,a,r):
    hist=t==PIL
    rev='f75c4f7' if hist else None
    path=P('runs')/r
    cfg=load(path/'resolved_config.json','a091514^' if hist else None)
    m=load(path/'metrics.json',rev)
    pv=cfg['provenance']
    if hist:m['total_params']=pv['total_params']
    s=pv['seed']
    assert r==pv['experiment_id'] and a==cfg['architecture'] and s in range(42,47) and s not in D[t,a]
    assert digest(cfg)==pv['config_hash'] and pv['config_hash'][:8] in r
    assert pv['experiment_group']=={L:'canonical_lang_b',O:'exploratory',PIL:'canonical_phase_b'}[t]
    assert cfg['data']['dataset_version']==pv['dataset_version']=={L:lang,O:od,PIL:pilot}[t]['dataset_version']
    assert cfg['data']['subset_fraction']==1 and m['epoch']==cfg['training']['epochs']==(50 if hist else 3)
    assert math.isclose(m[V],m['val/loss']) and m['dispatch/overflow_tokens']==0 and m['dispatch/evals_per_token']==1
    if not hist and a=='more':assert cfg['model']['routing_persistence']=='per_token'
    if t==O: assert pv['config_hash'] in od['arms'][a]['config_hash']
    else: assert lookup((lang if t==L else pilot)['admitted_runs'],r,'run_dir')['provenance']['config_hash']==pv['config_hash']
    for group in ['training','data']:cfg[group].pop('subset_seed',None)
    configs[t,a].add(digest(cfg))
    meta_id=dict(task=t,architecture=N[a],seed=s,run_id=r)
    sources.append(dict(**meta_id,dataset=pv['dataset_version'],split=pv['train_split_version'],group=pv['experiment_group'],hash=pv['config_hash'],commit=pv['code_git_commit'],dirty=pv['code_git_dirty'],hardware=pv.get('gpu_name') or 'not recorded',epochs=m['epoch'],params=m['total_params'],selection='final epoch',best_is_last=m[V]==m['best_val_loss']))
    epochs=list(csv.DictReader(raw(path/'results.tsv',rev).splitlines(),delimiter='\t'))
    assert len(epochs)==m['epoch'] and abs(float(epochs[-1]['val_loss'])-m[V])<1e-6
    for e in epochs:
        ep[t,a].append(dict(**meta_id,epoch=int(e['epoch']),train_task_loss=float(e['train_task_loss']),val_task_loss=float(e['val_loss']) if e['val_loss'] not in ('nan','N/A') else 'N/A'))
    if hist:
        z=load(path/'val_depth_offline.json',rev)
        m.update({k:v for k,v in z.items() if k.startswith('val_offline/')})
    if t==L:
        m['test/task_loss']=load(path/'test_split_metrics.json')['test/task_loss']
        for k in ['mean_loss','blocks_per_sec']:m['pile/'+k]=lookup(ctrl['cells'],r)[k]
        z=lookup(cost,r)
        assert abs(z['val_loss']-m[V])<1e-6 and z['config_hash']==pv['config_hash']
        for k in ('attention_steps','attention','ffn_plus_halt','heads','router','dense_matrix_flops_per_token','wasted_query_fraction','exit_mean'):
            m['replay/'+k]=z[k]
        for k in range(7 if a!='moe' else 1):
            m['forced/d'+str(k+1)]=lookup(lc[k]['cells'],r)['mean_loss']
    if t==O:
        z=lookup(oc,r,'run_dir')
        assert abs(m['best_val_loss']-z['learned_val_task_loss'])<1e-5
        for k in ('margin_matched','margin_best','best_uniform_depth','depth_matched_d','learned_val_task_loss','learned_mean_depth'):
            m['checkpoint/'+k]=z[k]
        for k,v in z['forced_val_task_loss'].items():m['forced/d'+k]=v
        if a!='moe':
            m['derived/realized_val_N']=sum(v*m['recursion/avg_depth_by_op/'+k] for k,v in C.items())/sum(C.values())
            if z['learned_val_task_loss']==m[V]:assert abs(m['derived/realized_val_N']-z['learned_mean_depth'])<1e-6
    if a!='mor':
        pim=m['routing_permutation_invariant']
        E=cfg['model']['num_experts']
        assert len(pim['per_family_matched'])==E
        if not hist:
            rr=lookup(cnt,r)
            assert rr['config_hash']==pv['config_hash'] and rr['best_is_last']==(m[V]==m['best_val_loss'])
            if rr['best_is_last']:assert rr['error_vs_last']<=1.01/sum(map(sum,rr['counts']))
        for j,lbl in enumerate(pim['per_family_matched']):
            assert lbl.startswith('E'+str(j+1)+'_')
            true=pos[j] if t==L else lbl
            for tag in ['per_family','per_family_matched']:
                d=pim[tag][lbl]
                pr.append(dict(**meta_id,mapping=tag,family=true,saved_label=lbl,expert=d.get('matched_expert',j),precision=d['precision'],recall=d['recall'],f1=d['f1'],support=d['support']))
                for kk in ['precision','recall','f1']:
                    m['derived/'+tag+'/'+kk+'/'+true]=d[kk]
        ys=sorted([m['expert_load/expert_%d_pct'%i] for i in range(E)],reverse=True)
        assert abs(sum(ys)-100)<0.01
        for i,v in enumerate(ys):m['derived/load_rank_%d_pct'%(i+1)]=v
    if a!='moe':
        m['derived/epoch_exit_N']=sum(i*m['depth_dist/step_%d_pct'%i] for i in range(1,8))/100
    if hist or (t==L and a=='moe' and 'perf/throughput_items_sec' not in m):
        m['derived/items_per_sec']=m['perf/throughput_tokens_sec']
        if t==L:m['derived/input_tokens_per_sec']=m['perf/throughput_tokens_sec']*256
    else:
        m['derived/items_per_sec']=m['perf/throughput_items_sec']
        m['derived/input_tokens_per_sec']=m['perf/throughput_tokens_sec']
    D[t,a][s]=m

for t in T:
    for a in A:
        if t==O:runs=od['arms'][a]['runs']
        else:runs=[r['run_dir'] for r in (lang if t==L else pilot)['admitted_runs'] if r['architecture']==a]
        assert len(runs)==5
        for r in runs:extract(t,a,r)
        assert len(configs[t,a])==1,(t,a)
        reference=(od['arms'] if t==O else (lang if t==L else pilot)['aggregate'])[a]['metrics'][V]
        v=[d[V] for d in D[t,a].values()]
        assert abs(mean(v)-reference['mean'])<1e-9 and abs(sd(v)-reference['std'])<1e-9

def vs(t,a,k=V):
    return [q[k] for s,q in sorted(D[t,a].items()) if num(q.get(k))]
def M(t,a,k=V):return mean(vs(t,a,k))
def S(t,a,k=V):return sd(vs(t,a,k))
def curve(t,a,k='val_task_loss'):
    return [mean([e[k] for e in ep[t,a] if e['epoch']==i and num(e[k])]) for i in range(1,4)] if t!=PIL else [mean([e[k] for e in ep[t,a] if e['epoch']==i and num(e[k])]) for i in range(2,51,2)]
def status(t,a,k):
    if a=='mor' and (k.startswith(('val/routing_','expert_load/','diag/','train/expert_load','train/entropy','train/switch','train/routing_balance','train/aux_routing','train/balance_')) and 'pos_partition' not in k):return 'single expert'
    if a=='moe' and (k.startswith(('depth_dist/','halt/','depth/','recursion/avg_depth','train/halting','train/ponder','val_offline/','val/avg_recursion','val/early_exit','val/forced_exit','val/mean_remainder','val/depth_allocation')) or k.endswith('/avg_recursion_steps') and k!='train/avg_recursion_steps'):return 'fixed one step'
    if k.startswith('train/halting_supervision'):return 'disabled'
    if k.startswith('depth/allocation') and t!=PIL:return 'no depth target'
    if k=='perf/throughput_tokens_sec' and (t==PIL or (t==L and a=='moe')):return 'legacy items/s'
    if k=='train/avg_recursion_steps':return 'fixed one step' if a=='moe' else 'logged last batch'
    if k.startswith('train/classification') or k.startswith('train/family_cls'):return 'disabled' if t!=PIL else 'measured'
    if k.startswith('train/step_routing'):return 'zero weight'
    if k.startswith('probe/'):return 'detached'
    if t==L and k.startswith(('val/routing_precision','val/routing_recall','val/routing_f1')):return 'legacy label: use family CSV'
    return 'measured'
write('manifest.csv',sources)
write('epoch_loss.csv',[r for g in ep.values() for r in g])
write('family_scores.csv',pr)
keys={k for q in D.values() for m in q.values() for k,v in m.items() if '/' in k and type(v) not in [dict,list]}
keys.update(['epoch','total_params','val/routing_accuracy','train/step_cls_ce','best_val_loss'])
for t in T:
    rows=[]
    for a in A:
        for k in sorted(keys):
            unit=status(t,a,k)
            if not any(k in m for m in D[t,a].values()) and not k in ['train/step_cls_ce','val/routing_accuracy','perf/gpu_peak_alloc_gib','perf/gpu_peak_reserved_gib','dispatch/router_calls','dispatch/router_calls_per_dispatch','dispatch/routing_persistence','perf/throughput_items_sec'] and not any(k in m for b in A for m in D[t,b].values()):continue
            vs0=[m.get(k,'N/A') for _,m in sorted(D[t,a].items())]
            valid=[v for v in vs0 if num(v)]
            skip=unit in ['fixed one step','single expert','disabled','no depth target']
            if skip:vs0=['N/A']*5
            if not valid and unit=='measured':unit='categorical' if any(v not in [None,'N/A'] for v in vs0) else 'unavailable'
            rows.append(dict(architecture=N[a],metric=k,status=unit,n_numeric=len(valid) if not skip else 0,mean=mean(valid) if not skip and len(valid)==5 else 'N/A',sample_sd=sd(valid) if not skip and len(valid)==5 else 'N/A',**{'seed_'+str(i+42):v for i,v in enumerate(vs0)}))
    write(t+'_metrics.csv',rows)
write('contrasts.csv',[dict(study=t,arm_a=N[a],arm_b=N[b],mean_difference_a_minus_b=M(t,a)-M(t,b),exact_p=exact(vs(t,a),vs(t,b)),partitions=252,scope='Holm family A, m=4' if t==L else 'descriptive, unadjusted') for t in T for a,b in itertools.combinations(A,2)])
checkrows=[]
for t,group in sub['arms'].items():
    for arch,v in group.items():
        for r in v['per_seed']:
            m=load(P('runs')/r['run_dir']/'metrics.json')
            c=load(P('runs')/r['run_dir']/'resolved_config.json')
            assert c['provenance']['experiment_group']=='subset_lang_sweep' and c['data']['dataset_version']==lang['dataset_version']
            assert digest(c)==c['provenance']['config_hash'] and abs(r['val_task_loss']-m[V])<1e-7
            rc=lookup(sv,r['run_dir'],'run_dir')
            assert rc['learned_matches_metrics']
            checkrows.append(dict(scale=t,arch=arch,seed=r['seed'],run=r['run_dir'],loss=m[V],depth=m.get('depth/mean') if arch!='MoE' else 1,forced_exit_rate=m.get('val/forced_exit_rate','N/A'),matched_margin=rc['margin_matched'],best_margin=rc['margin_best']))
assert len(checkrows)==45
write('subset_proxies.csv',checkrows)
if __name__=='__main__':
    for t in T:
        for a in A:print(t,a,curve(t,a)[:3],M(t,a),S(t,a))
