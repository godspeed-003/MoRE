"""Create the white paper from verified tables and checkpoint diagnostics."""
from graphics import *
ref='MoRE  /  13 December 2026     •     Base revision 9bf464d     •     Five seeds per architecture'
wl='WikiText-103   /   results/language/results.json   +   runs/<id>/metrics.json'
op='Exploratory arithmetic   /   results/opdiff/summary.json   +   opdiff_v4/meta.json'
ar=['mor','more']
rt=['moe','more']
def trio(k,t=L):return [M(t,a,k) for a in A]
def modelbars(y,k,mx,display,t=L):
    bars(X,y,w,list(N.values()),trio(k,t),mx,display)
header('01    Findings','Routing and recursion in MoRE',
       'MoR predicts WikiText best. MoRE retains 72% of the gain over MoE and runs faster than MoR. On arithmetic, MoRE has the lowest mean loss, with substantial uncertainty about its lead over MoR.',ref)
strip(184,L,3.44,4.01,[3.5,3.6,3.7,3.8,3.9,4.0],'Language   /   WikiText-103')
strip(362,O,.15,.46,[.15,.2,.25,.3,.35,.4,.45],'Arithmetic   /   opdiff-v4, exploratory')
small(520,'Dots show final validation cross-entropy for seeds 42–46. Black ticks mark means. Labels give mean ± sample SD in nats per scored token. The tasks have different vocabularies and masks. Compare arms within each panel.')
pair(569,('Where routing helps in practice','On the same capped text sample, MoRE processes 310 blocks/s against 212 for MoR. Including attention, its estimated validation matrix work is 32.7% of MoR’s. MoE is fastest at 1,119 blocks/s.'),('What the models failed to learn','MoRE hits the seven-step cap on 98.1% of language positions. All three models fail on arithmetic recurrences longer than those in training. Expert load and label agreement cannot substitute for predictive accuracy.'),705)
note(711,'Decision for the next experiment','Keep MoR as the language quality baseline. Test MoRE at equal active width and against a trained fixed-depth control before attributing its speed or accuracy to adaptive specialization.',77)
done()

header('02    Design','What the comparison holds fixed',
       'Each study gives the three architectures the same input records and training epochs. Matching stored parameters leaves large differences in the amount of work each token receives.',ref)
title(178,'One block, three choices of computation')
for j,(a,s1,s2) in enumerate([('moe','One pass','Each token selects one independent feed-forward network (FFN).'),('mor','Shared recursion','One wide FFN serves every token. A halting head chooses exit depth.'),('more','Persistent route','After attention, a token selects one FFN and reuses it until exit.')]):
    y=195+51*j
    box(X,y,w,46,shade(pal[a],.08))
    text(X+11,y+28,N[a],13,'B',pal[a])
    text(X+82,y+17,s1,10.6,'B')
    text(X+82,y+34,s2,10,'S',txt,limit=w-91)
tb(369,['Study','Arm','Parameters','Active FFN','Experts','Passes'],
   [[tname,N[a],f'{int(M(t,a,"total_params")):,}',str((24 if t==L else 28) if a=='mor' else 4)+' × d',str((6 if t==L else 7) if a!='mor' else 1),'1' if a=='moe' else '1–7'] for t,tname in [(L,'Language'),(O,'Arithmetic')] for a in A],
   [111,69,108,102,79,79],21,10,left=(0,1))
small(536,'Both studies use d = 256, tied input and output embeddings, AdamW and three epochs. Training covers 134.74M input positions per epoch for language and 112.90M for arithmetic. The latter protocol was exploratory.')
pair(585,('Primary decision rule','Use final validation task loss. The saved val/loss agrees with val/task_loss. A lower cross-entropy (CE) means higher probability assigned to the observed targets. Scores use teacher forcing.'),('Strength of the evidence','Each test reallocates ten seed losses into two groups of five in all 252 ways. The two-sided p-value counts absolute mean gaps at least as large as observed. Five seeds constrain precision.'),700)
note(712,'Reading the figures','Unless labeled otherwise, plotted points are five-seed means. Uncertainty is sample SD across trained models. The pilot and subset runs are separate studies. N/A marks an unavailable or inapplicable measurement.',76)
done()

header('03    Language quality','Recursion leads on WikiText-103',
       'Validation and test give the same ordering. MoRE closes 0.311 of the 0.433 nats separating MoE from MoR. All three curves are still improving at the end of the training budget.',wl)
key(171,404)
for i,(key0,lab) in enumerate([('train_task_loss','Training CE'),('val_task_loss','Validation CE')]):
    lines(X+282*i,208,266,129,{a:curve(L,a,key0) for a in A},[1,2,3],[3.4,3.8,4.2,4.6,5.0],lab+'   /   nats per token')
small(377,'Epochs 1–3. The BPE vocabulary contains 8,192 tokens. Each 256-token block supplies 255 predictions. All models beat the 4.9849-nat bigram reference.')
mr(L,[('Validation CE',V,4),('Test CE','test/task_loss',4),('Perplexity','val/perplexity',2),('Bits per token','val/bits_per_token'),('Nats below bigram','val/nats_below_bigram_floor'),('Capped Pile CE','pile/mean_loss')],y=418,h=21)
small(584,'Perplexity is exp(CE) and bits per token is CE / ln(2), transformed before averaging seeds. A larger gap below the bigram reference is better. Each WikiText pair gives p = 2/252 and survives Holm correction with four slots. Registration was partial. The trained fixed-depth comparison is missing.',until=625)
note(645,'The ranking changes on a different text sample','For 1,500 blocks from 943 Pile documents capped at 512 tokens each, MoRE leads MoR by 0.211 nats (uncorrected p = 0.0238). This exploratory shift uses the WikiText tokenizer. The earlier Pile draw overlaps the source. BLiMP shows no clear gap between the recursive models and EWoK stays near chance.',101)
small(769,'Additional sources   /   test_split_metrics.json, ood_pile_capped.json, blimp.json, ewok.json and confirmatory_tests.json.')
done()

header('04    Arithmetic quality','The arithmetic lead has limits',
       'MoRE beats MoR in four of five seeds. Its mean advantage of 0.0549 nats has an exploratory p-value of 0.135. The observed loss SD is 4.82 times smaller, driven in part by MoR seed 43.',op)
mr(O,[('Validation CE',V,4),('Token accuracy (%)','val/accuracy',2,100),('Exact match (%)','val/exact_match',2,100)],y=172)
small(281,'Each row packs 16 examples. We score eight hexadecimal answer digits and EOS. Exact match requires all nine teacher-forced predictions to be correct. The validation set contains 112,000 examples.')
title(339,'Performance across epochs and recurrence lengths')
key(364,401)
lines(X,398,258,129,{a:curve(O,a) for a in A},[1,2,3],[.1,.2,.3,.4,.5,.6],'Validation CE   /   epoch')
lines(X+275,398,273,129,{a:[100*kstat(a,k) for k in range(1,8)] for a in A},range(1,8),[0,25,50,75,100],'F(k) token accuracy (%)   /   k',band=(4,'Held out'))
small(568,'The local nibble recurrence F(k) appeared at k = 1–4 in training. Despite the internal split name “interp”, k = 5 also lies beyond training. The reference of 16.7% assumes correct EOS and eight uniform guesses.')
pair(616,('In range','MoRE gets 99.8% of F(2) tokens right and 66.1% of F(4). Depth stays near 4.45 steps. The controller changes little as the same operation is iterated more times.'),('Beyond training','All three arms fall near the guessing reference on k = 5–7. Exact match is effectively zero. Only MoRE seed 43 gets one example right at k = 6. The evidence does not support reliable extrapolation.'),756)
small(781,'The 37-symbol arithmetic vocabulary makes absolute CE incomparable with the language task.')
done()

header('05    Operation breakdown','Which operations improved?',
       'Multiplication and repeated transformations leave the most room for improvement. The large gains on some operations coexist with near-ceiling accuracy for simple bitwise operations.',op)
tag(172,'Validation accuracy (%) and realized mean steps by operation')
ops=['AND','OR','XOR','NOT','SHL','SHR','REV','MIN','MAX','ADD','SUB','MUL','DIV','MOD','SORT','MEDIAN','F1','F2','F3','F4','GCD']
rows=[]
for k in ops:
    v=trio('val/accuracy_by_op/'+k,O)
    steps=[M(O,a,'recursion/avg_depth_by_op/'+k) for a in ar]
    rows.append([k,f'{C[k]:,}']+[f'{z*100:.1f}' for z in v]+[f'{z:.2f}' for z in steps])
tb(187,['Op','Examples','MoE %','MoR %','MoRE %','MoR N','MoRE N'],rows,[78,85,77,77,77,77,77],19.5,9.6,highlight=(12,18,19,20))
small(637,'N counts executed FFN steps over all 24 positions per example, including the prompt. MoE always uses one. Accuracy covers the nine scored positions only. Highlighting identifies multiplication and F(2–4). Scores round to one decimal place.')
note(701,'An operation can be hard even when its assigned depth barely changes','MoRE uses more steps than MoR on each operation group. On GCD both score about 97.8%. On multiplication the gap is 5.2 percentage points. The extra depth alone cannot explain these differences because active width and routing also change.',88)
done()

header('06    Language depth','MoRE usually spends all seven steps',
       'MoR exits earlier and allocates more steps to tokens with higher model loss. MoRE’s average exit depth varies by less than 0.01 across the six part-of-speech groups.', 'WikiText-103   /   depth histograms, validation ACT summaries and stratified_val_d1–d7.json')
key(172,469,ar)
lines(X,210,264,122,{a:by(L,a,[f'depth_dist/step_{k}_pct' for k in range(1,8)]) for a in ar},range(1,8),[0,25,50,75,100],'Training exits (%)   /   step')
lines(X+282,210,266,122,{a:by(L,a,[f'forced/d{k}' for k in range(1,8)]) for a in ar},range(1,8),[0,6,12,18,24],'Forced validation CE   /   depth',refs={a:M(L,a) for a in ar})
small(370,'Left shows the final training epoch. Right shows the same checkpoints run at uniform depth. Dashed lines show the learned-policy CE. Each seed can mix states through adaptive computation time (ACT).')
mr(L,[('Training mean exit step N','derived/epoch_exit_N'),('Training forced exits (%)','halt/forced_exit_rate',2,100),('Scored validation N','depth/mean'),('Validation forced exits (%)','val/forced_exit_rate',2,100),('Validation early exits (%)','val/early_exit_rate',2,100),('Validation ponder N + R','val/avg_recursion_steps'),('Depth vs token loss, Spearman ρ','depth/spearman_vs_model_loss')],y=412,h=20.8,arms=ar,first=241)
small(598,'Validation rates use all input positions. Mean depth and rank correlation use the 255 scored positions per block. N counts steps. R is the unused probability mass assigned to the final state. Training halt mass sums to one.')
note(657,'Forcing changes both the schedule and the readout','Forcing seven steps raises MoR loss by 1.471 nats and MoRE loss by 0.060. MoR’s best common forced depth is four, still 0.540 nats worse. A forced run uses the final state instead of the learned mixture. Only a separately trained fixed-depth control can test whether learning ACT was necessary.',105)
done()

header('07    Arithmetic depth','Arithmetic uses a wider range of depths',
       'The controller exits before the cap on 92% of MoR positions and 72% of MoRE positions in validation. Replacing the learned policy by a rounded uniform depth costs both models accuracy.', 'opdiff-v4   /   final metrics and results/opdiff/depth_control.json   •   Checkpoint controls are exploratory')
key(171,469,ar)
lines(X,208,264,116,{a:by(O,a,[f'depth_dist/step_{k}_pct' for k in range(1,8)]) for a in ar},range(1,8),[0,20,40,60,80,100],'Final training exits (%)   /   step')
lines(X+282,208,266,116,{a:by(O,a,[f'forced/d{k}' for k in range(1,8)]) for a in ar},range(1,8),[0,1,2,3,4],'Forced checkpoint CE   /   depth',refs={a:M(O,a,'checkpoint/learned_val_task_loss') for a in ar})
small(361,'Dashed lines show learned CE at each arm’s saved best checkpoints. MoRE seed 46 peaked before the last epoch. Its CE is 0.2119 at the checkpoint and 0.2213 in the final metrics.')
mr(O,[('Final validation N','derived/realized_val_N'),('Final validation N + R','val/avg_recursion_steps'),('Final validation cap rate (%)','val/forced_exit_rate',2,100),('Checkpoint N','checkpoint/learned_mean_depth'),('Checkpoint CE','checkpoint/learned_val_task_loss',4),('Rounded-depth CE increase','checkpoint/margin_matched'),('Best uniform CE increase','checkpoint/margin_best')],arms=ar,first=243,h=21,y=407)
pair(602,('Averages hide large differences','The median rounded-depth penalty is 0.282 nats for MoR and 1.018 for MoRE. One MoR run contributes 2.898. Even with similar mean penalties, the seed distributions differ.'),('Spending more steps','Selecting the best uniform depth separately on validation shrinks the gap. MoRE usually favors five or six steps. These use more work than its learned schedule and benefit from validation selection.'),735)
small(760,'The estimated final N weights operation-specific means by example counts on page 5. No reference depth is specified for this dataset. Absolute and relative curriculum allocation errors are therefore N/A.')
done()

header('08    Expert diagnostics','Soft balance can hide a busy expert',
       'MoE sends two thirds of language dispatches to one expert. On arithmetic its load is nearly uniform. MoRE spreads language work more evenly but concentrates arithmetic work.', 'Final training epoch   /   expert_load, train/entropy_term and diag metrics   •   No routing comparison for MoR')
key(166,467,rt)
for i,(t,n,lab) in enumerate([(L,6,'Language'),(O,7,'Arithmetic')]):
    lines(X+282*i,206,266,138,{a:by(t,a,[f'derived/load_rank_{j}_pct' for j in range(1,n+1)]) for a in rt},range(1,n+1),[0,20,40,60,80],lab+'   /   share of dispatches (%)')
small(383,'Expert rank runs from busiest to quietest. Each seed is sorted separately to avoid averaging away a different busy expert in every run. Exact index shares are in the supplementary CSVs.')
tb(432,['Measure','Lang. MoE','Lang. MoRE','Arith. MoE','Arith. MoRE'],[[lab]+[fmt(t,a,k,3) for t in [L,O] for a in rt] for lab,k in [('Soft H / log(E)','train/entropy_term_normalized'),('Hard H / log(E)','train/expert_load_entropy_normalized'),('Mean cosine','diag/mean_pairwise_cosine_sim'),('Max cosine','diag/max_pairwise_cosine_sim')]], [124]+[106]*4,23,9.6)
pair(576,('Soft and hard entropy','For shares p, entropy is −Σ p log(p). Dividing by log(E) sets a uniform distribution to one. The soft statistic uses mean router probabilities. Hard load uses actual dispatches, including repeated calls.'),('Parameter differentiation','The pairwise cosines are consistent with differentiated parameterizations. Similarity is highest for arithmetic MoRE. These measures alone establish neither orthogonality nor functional roles.'),715)
note(720,'What counts as collapse?','No routed validation run reports a completely unused expert. Concentrated traffic can still hurt capacity or learning. For one expert, normalized entropy and pairwise cosine are undefined.',69)
done()

for t in [L,O]:
    langpage=t==L
    header('09    Language routing' if langpage else '10    Arithmetic routing',
           'Both routers track part of speech' if langpage else 'Label agreement falls as accuracy rises',
           'MoRE’s adjusted mutual information (AMI) is 0.180 against 0.025 for a shuffled control. MoE scores 0.164 against 0.036. Both exceed these controls, though family boundaries remain mixed.' if langpage else 'MoRE predicts arithmetic more accurately than MoE with much weaker alignment to the seven operation groups. Reproducing the hand-defined partition is a poor objective for this comparison.',
           'Validation   /   routing_counts.json (best checkpoint) and family_scores.csv (final epoch)')
    for j,a in enumerate(rt):matrix(t,a,X+282*j,172,266)
    y=172+23+len(labels[t])*23
    small(y+18,'Best checkpoints. Each row shows percentages of a family sent to each slot. Hungarian matching maximizes the diagonal count per seed before averaging row percentages. Darker means a larger share. Rounding affects totals.' if langpage else 'Best checkpoints. Rows show percentages per group, matched as on page 9. Slot 2 includes shifts, reversal, min and max. MoRE seed 46 differs from the final epoch, so the matrix and recall table use different checkpoints.')
    tag(y+64,'Final epoch   /   precision, recall and F1 after matching')
    end=matchtable(t,y+76)
    small(end+18,'Precision asks what fraction of a slot comes from that family. Recall asks what fraction of the family reached its slot. F1 is their harmonic mean, computed within seed. The supplement includes the unmatched measures.')
    rows=[('Raw agreement','val/routing_agreement_with_'+('pos' if langpage else 'group')),('Matched agreement','val/routing_hungarian_accuracy'),('AMI','val/routing_ami'),('Purity','val/routing_purity'),('Raw macro recall','val/routing_macro_recall'),('Matched macro recall','val/routing_matched_macro_recall')]
    end=mr(t,rows,arms=rt,first=200,y=end+49,h=17.4,z=9.4)
    small(end+19,'POS is a diagnostic prior. The logged POS partition entropy (0.894 where present) describes the label mix. Its value can appear even for MoR. Family names here follow the dataset index, correcting legacy arithmetic labels.' if langpage else 'Macro recall weights families equally. AMI adjusts for chance. Purity counts the dominant family in each expert, allowing multiple experts to represent the same family.',until=795)
    done()

header('11    Objective','What moves the training loss?',
       'Task CE dominates both current studies. The auxiliary terms shape gradients and can change training even when their weighted contribution to the total is small.', 'Final training epoch   /   code/more/engine.py, code/more/model.py and results_exp.md')
for y,t,lab in [(168,L,'WikiText-103'),(400,O,'opdiff-v4')]:
    tag(y,lab+'   /   training components')
    rows=[]
    for lbl,k in [('Task CE','train/task_loss'),('Weighted total','train/total_loss'),('Soft entropy H','train/entropy_term'),('Switch auxiliary S','train/switch_aux_term'),('Balance S − H','train/routing_balance_loss'),('|Weighted balance| / CE (%)','train/balance_to_task_ratio'),('Ponder cost','train/ponder_cost'),('Detached family probe CE','probe/family_ce')]:
        rows.append([lbl]+['N/A' if (a=='mor' and ('balance' in k or 'entropy' in k or 'switch' in k)) or (a=='moe' and 'ponder' in k) else fmt(t,a,k,4 if 'ratio' in k or k.endswith('task_loss') or k.endswith('total_loss') else 3,100 if 'ratio' in k else 1) for a in A])
    tb(y+12,['Term','MoE','MoR','MoRE'],rows,[179,123,123,123],21,9.8,highlight=(1,))
pair(625,('Balance and halting','Switch combines hard fractions with soft probabilities, scaled by expert count. Balance has weight 0.001. ACT uses mean(N + R) / 8 with its weight ramped to 0.001 over the first 20% of optimizer steps.'),('Supervision and aliases','Family classification, step routing and halt supervision contribute zero. The family probe reads detached states. A logged step loss has zero weight. Routing balance and auxiliary routing are aliases, as are halting loss and ponder cost.'),751)
small(777,'Negative balance can push the weighted total below task CE. Validation task loss remains the predictive measure.')
done()

header('12    Cost and throughput','Attention changes the cost estimate',
       'A replay of all 15 language checkpoints reproduced validation CE within 0.000001 nats. Every recursive batch executed seven full attention passes. Active FFN work follows token exits.', 'Replay   /   language_compute.json   •   Timed evaluation   /   results/language/ood_pile_capped.json')
title(175,'Validation matrix work per input token')
modelbars(199,'replay/dense_matrix_flops_per_token',55e6,lambda q:f'{q/1e6:.2f}M FLOPs')
small(288,'Count a multiply-add as two FLOPs. Each executed attention pass adds 8d² + 4Sd per input slot at length S = 256. Totals include active FFNs, halt and router projections, vocabulary and probe heads. Dense attention includes the masked triangle. Kernel instructions, elementwise work and memory traffic differ.')
title(361,'Same-device inference on the capped Pile sample')
modelbars(383,'pile/blocks_per_sec',1200,lambda q:f'{q:,.0f} blocks/s')
small(468,'MoRE uses 32.7% of MoR’s counted matrix work on WikiText, up from the draft’s 25% when attention was omitted. Measured Pile throughput is 1.46× MoR. The FLOP ratio cannot predict wall time by itself.')
tag(520,'Final training epoch   /   cross-device rates are descriptive')
tb(535,['Task','Arm','Dispatch M','Calls / pass','Items/s','k tok/s','Alloc GiB','Rsv GiB'],
   [[lab,N[a]]+[fmt(t,a,k,d,m,False) for k,d,m in [('dispatch/tokens_dispatched',1,1e-6),('dispatch/router_calls_per_dispatch',3,1),('derived/items_per_sec',1,1),('derived/input_tokens_per_sec',1,.001),('perf/gpu_peak_alloc_gib',2,1),('perf/gpu_peak_reserved_gib',2,1)]] for t,lab in [(L,'Text'),(O,'Arith.')] for a in A],
   [57,57,83,82,62,60,74,73],19,9.3,left=(0,1))
small(689,'Dispatch M counts millions of active token-steps. Every arm evaluates one FFN per dispatch, with unlimited capacity, zero overflow and noise off. MoRE calls its router once and reuses the result. MoR has a trivial single choice. Peak allocated memory belongs to tensors. Reserved memory includes allocator cache.')
small(742,'Language hardware varied. Legacy MoE records blocks/s, converted here using 256 tokens. An arithmetic item has 384 tokens. MoR seed 45 required a retry after running out of memory and reserved 12.84 GiB. Treat training speeds with caution. The CSVs include SD, maximum load, call counts and expert counts.',until=790)
done()

header('13    Data sensitivity','The ordering changes with data volume',
       'In 45 separate language runs, MoRE leads MoR at the two smaller fractions. At 40% the mean ordering reverses and the difference is unresolved. These runs are proxies.', 'Exploratory   /   results/language/subset_sweep.json and depth_control_langsub.json')
scales=list(sub['arms'])
def subvals(i,a,k):
    return [r[k] for r in checkrows if r['scale']==i and r['arch']==N[a]]
def subs(a,k):return [mean(subvals(i,a,k)) for i in scales]
key(173,399)
labs=['2.5%','10%','40%']
lines(X,216,265,140,{a:subs(a,'loss') for a in A},labs,[3.5,4,4.5,5,5.5],'Validation CE   /   training fraction')
lines(X+282,216,266,140,{a:[v*100 for v in subs(a,'forced_exit_rate')] for a in ar},labs,[0,25,50,75,100],'Validation cap rate (%)   /   fraction')
small(393,'Each fourfold increase adds both training examples and updates. The prefixes are nested by seed. The full study is kept separate because the run protocol and hardware histories differ.')
rows=[]
for j,i in enumerate(scales):
    b,m=subvals(i,'mor','loss'),subvals(i,'more','loss')
    rows.append([labs[j]]+[f'{subs(a,"loss")[j]:.4f}' for a in A]+[f'{mean(m)-mean(b):+.4f}',f'{exact(m,b):.4f}',f'{subs("more","matched_margin")[j]:.3f}'])
tb(443,['Fraction','MoE','MoR','MoRE','Δ CE','Exact p','Force gap'],rows,[82,72,72,72,76,79,95],25)
small(566,'Δ CE is MoRE minus MoR, calculated from run-level losses. Negative favors MoRE. A previous Markdown column reversed the operands. Tests are two-sided and unadjusted. Force gap is the extra CE at MoRE’s rounded mean depth.')
note(628,'There is no measured crossover point','The MoRE forced-depth penalty shrinks as more validation positions reach the cap. This finding weakens a simple prediction of increasing relative advantage with more data. Separating data diversity from training time requires an equal-update experiment.',91)
small(755,'Scaling implication   /   The 40% result and the three-epoch full comparison cannot establish the ordering for a billion-parameter model or a different tokenizer.')
done()

header('14    Historical pilot','The scalar pilot tested a different task',
       'In the earlier 50-epoch regression experiment, all three models beat the mean-prediction MSE of 0.080914. MoR has the lowest mean. MoRE and MoE are unresolved (p = 0.659).', 'more6-v1   /   git f75c4f7, results/results.json, val_depth_offline.json and phase10_ablations_result.json')
strip(177,PIL,.06245,.0636,[.0625,.0628,.0631,.0634],'Final validation MSE')
key(343,400)
lines(X,380,w,114,{a:curve(PIL,a) for a in A},[str(j) if j in [2,10,20,30,40,50] else '' for j in range(2,51,2)],[.061,.064,.067,.070,.073,.076],'Mean validation MSE   /   measured every second epoch',marks=False)
mr(PIL,[('Matched routing accuracy','val/routing_hungarian_accuracy'),('Routing AMI','val/routing_ami'),('Allocation error, steps','val_offline/depth_allocation_error_abs'),('Relative allocation error','val_offline/depth_allocation_error_rel')],y=535,h=20)
small(654,'Allocation error averages the absolute deviation from the prescribed curriculum depth. Relative error divides by target depth. A constant two steps scores 0.8703, beating both controllers. The pilot used a live family loss with weight 0.5. Its confusion counts are unavailable.',until=692)
note(708,'What failed in the pilot','Supervised routing aligned labels perfectly but worsened prediction. Dense blending also hurt. The nominal fixed-depth improvement failed multiple-testing correction. None of these is evidence for the same effect on text.',81)
done()

header('15    Conclusions','What the evidence supports',
       'The strongest result is the trade-off between language quality and inference speed. A claim that specialization causes efficient adaptive reasoning still needs an experiment that isolates it.',ref)
for j,(a,head,body) in enumerate([('moe','Fastest baseline','One sparse pass gives the highest throughput and the largest validation loss in both current studies. Stronger arithmetic group agreement does not translate into better answers.'),('mor','Best in-domain language quality','MoR leads on WikiText validation and test. Its larger active FFN and repeated attention cost more. On arithmetic, one weak seed widens the uncertainty about its average.'),('more','Lower cost than MoR, mixed adaptive behavior','MoRE gives up 0.122 nats on WikiText while leading on the capped Pile sample and averaging the lowest arithmetic CE. Near-cap language depth and failure at unseen k constrain the interpretation.')]):
    y=176+j*96
    line(X,y,R,y)
    text(X,y+24,N[a],13.4,'B',pal[a])
    text(X+78,y+24,head,12,'B')
    para(y+44,body,X+78,w-78,10.6,14.3,until=y+86)
title(491,'Two controls that would change the conclusion')
para(516,'Train a fixed-depth model with comparable active work and the same readout. Then train a single-expert baseline at MoRE’s active width. Report stored parameters, measured throughput and cost separately. For extrapolation, hold out iteration counts before choosing the architecture.',until=567)
tag(602,'Evidence and reproducibility')
small(623,'The supplement contains 45 run identities, 45 separate subset runs, per-seed metrics, epoch traces, family scores, exact contrasts, raw checkpoint counts, replay costs and analysis code. The project artifacts are authoritative. Local offline W&B histories could not be identified with this complete matrix.',until=665)
small(685,'We checked config hashes, seed-independent configurations within arms, dataset versions and saved aggregates. Pilot evidence comes from Git history. The language matrix spans four revisions and 14 dirty worktrees. A replay checks the saved weights and inputs, while training reproducibility remains untested.',until=729)
small(750,'Source guide   /   See RESEARCH_STATE.md for run selection and earlier failures, IJCNN_AUDIT.md for manuscript corrections and analysis/whitepaper/README.md for reproduction. The manuscript and original measurements are unchanged.',until=790)
done()
c.save()
print(doc,errors)
assert not errors
