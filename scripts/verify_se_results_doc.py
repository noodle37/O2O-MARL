"""Verify every number in the results document against the logs (block-index based)."""
import json, os, glob, re, pickle
import numpy as np
from scipy import stats as st

DOC = 'documentation/experiment_reports/se_exploration_results_five_arms_20261215.md'
ARMS = ['indep', 'single', 'C', 'D', 'E']
lines = open(DOC).read().splitlines()

blocks, cur = [], []
for line in lines:
    s = line.strip()
    if s.startswith('|'):
        cur.append(s)
    elif cur:
        blocks.append(cur)
        cur = []
if cur:
    blocks.append(cur)


def nums(row):
    out = []
    for c in [x.strip() for x in row.strip().strip('|').split('|')][1:]:
        for m in re.findall(r'[\u2212-]?\d+(?:\.\d+)?', c):
            out.append(float(m.replace('−', '-')))
    return out


errors, checked = [], 0


def check(tag, block_idx, data_row, expected, tol=6e-4):
    if block_idx in (2, 12, 13, 14, 15):
        tol = 0.05
    global checked
    row = blocks[block_idx][data_row + 2]
    got = nums(row)
    if len(got) != len(expected):
        errors.append(f'{tag}: count got={len(got)} expect={len(expected)} -> {got}')
        return
    for i, (g, e) in enumerate(zip(got, expected)):
        checked += 1
        if abs(g - e) > tol:
            errors.append(f'{tag}[{i}]: doc={g} computed={e:.6f}')


def load(arm):
    ev, se = {}, []
    for line in open(f'checkpoints/se_exp_{arm}_3s/seed1/online.jsonl'):
        d = json.loads(line)
        if 'evaluation/win_rate' in d:
            ev.setdefault(d['t_env'], d)
        if 'se/n_episodes' in d:
            se.append(d)
    return sorted(ev.values(), key=lambda d: d['t_env']), sorted(se, key=lambda d: d['t_env'])


EVAL = {a: load(a) for a in ARMS}
SE = {a: EVAL[a][1] for a in ARMS}

win = {a: [r for r in SE[a] if r['t_env'] <= 100000] for a in ARMS}
sel = [win['indep'][0], win['indep'][1], win['single'][0]]
LAB = [('全队阵亡率', 'se/wipe_rate'), ('超时率', 'se/timeout_rate'), ('胜利占比', 'se/win_rate'),
       ('平均 episode 长度', 'se/mean_length'), ('低回报占比', 'se/low_return_frac'),
       ('平均回报', 'se/mean_return'), ('回报 10% 分位', 'se/return_p10'),
       ('负 TD 误差比例', 'se/td_frac_neg'), ('正 TD 误差比例', None), ('负 TD 误差平均幅度', 'se/td_mean_abs_neg'),
       ('同时偏离贪心的 agent 数', 'se/mean_dev'), ('episode 级 Q 高估', 'se/mean_overestimation')]
for i, (label, key) in enumerate(LAB):
    exp = [1 - float(s['se/td_frac_neg']) for s in sel] if key is None else [float(s[key]) for s in sel]
    check(f'3.1 {label}', 2, i, exp)

for w_ in range(6):
    lo, hi = w_ * 500000, (w_ + 1) * 500000
    exp = []
    for a in ARMS:
        rws = [r for r in EVAL[a][0] if lo <= r['t_env'] < hi]
        exp += [float(np.nanmean([r['evaluation/q_bias'] for r in rws])),
                float(np.nanmean([r['evaluation/q_overestimate_rate'] for r in rws]))]
    check(f'3.2 w{w_}', 3, w_, exp)

for w_ in range(6):
    lo, hi = w_ * 500000, (w_ + 1) * 500000
    exp = []
    for key in ['se/td_frac_neg', 'se/wipe_rate', 'se/mean_dev']:
        for a in ['indep', 'single']:
            rws = [r for r in SE[a] if lo <= r['t_env'] < hi]
            exp.append(float(np.mean([r[key] for r in rws])))
    check(f'3.3 w{w_}', 4, w_, exp)


def steps_for(a):
    out = []
    for p in glob.glob(f'logs/se_rank_inv/{a}_t*.json'):
        m = re.search(r'_t(\d+)\.json$', p)
        if m:
            out.append((int(m.group(1)), f't{m.group(1)}'))
    out.sort()
    return [t for _, t in out]


def inv(a, tag):
    p = f'logs/se_rank_inv/{a}_{tag}.json'
    if not os.path.exists(p):
        return None
    s = json.load(open(p))['summary']
    return dict(pool=1 - s['pooled']['concordance'], long=1 - s['by_kind']['long']['concordance'],
                top=1 - s['by_kind']['top']['concordance'],
                rg_pool=s['pooled']['median_abs_return_gap'], rg_long=s['by_kind']['long']['median_abs_return_gap'],
                qg_long=s['by_kind']['long']['median_abs_q_gap'])


for blk, kind in [(5, 'pool'), (6, 'long'), (7, 'top')]:
    for i, nominal in enumerate(['0.5M', '1.0M', '1.5M', '2.0M', '2.5M', 'final']):
        exp = []
        for a in ARMS:
            tag = 'final' if nominal == 'final' else steps_for(a)[i]
            exp.append(inv(a, tag)[kind])
        check(f'4 {kind} {nominal}', blk, i, exp)

for i, a in enumerate(ARMS):
    v = inv(a, 'final')
    check(f'4.5 {a}', 8, i, [v['pool'], v['long'], v['top'], v['rg_pool'], v['rg_long'], v['qg_long']])

for w_ in range(6):
    lo, hi = w_ * 500000, (w_ + 1) * 500000
    exp = []
    for a in ARMS:
        rws = [r for r in EVAL[a][0] if lo <= r['t_env'] < hi]
        wr = np.array([r['evaluation/win_rate'] for r in rws])
        ne = np.array([float(r.get('evaluation/n_episodes', 32) or 32) for r in rws])
        exp.append(float((wr * ne).sum() / ne.sum()))
    check(f'5.1 w{w_}', 9, w_, exp)
for i, a in enumerate(ARMS):
    exp = []
    for w_ in range(6):
        lo, hi = w_ * 500000, (w_ + 1) * 500000
        rws = [r for r in EVAL[a][0] if lo <= r['t_env'] < hi]
        ne = [float(r.get('evaluation/n_episodes', 32) or 32) for r in rws]
        exp += [float(len(rws)), float(sum(ne))]
    check(f'5.1 count {a}', 10, i, exp)

for i, a in enumerate(ARMS):
    late = [r for r in EVAL[a][0] if 2500000 <= r['t_env'] < 3000000]
    se_late = [r for r in SE[a] if 2500000 <= r['t_env'] < 3000000]
    wr = np.array([r['evaluation/win_rate'] for r in late])
    ne = np.array([float(r.get('evaluation/n_episodes', 32) or 32) for r in late])
    exp = [float((wr * ne).sum() / ne.sum()),
           float(np.mean([r['evaluation/win_rate'] for r in EVAL[a][0][-30:]])),
           float(np.nanmean([r['evaluation/q_bias'] for r in late])),
           float(np.nanmean([r['evaluation/q_overestimate_rate'] for r in late]))]
    for key in ['se/mean_overestimation', 'se/low_return_frac', 'se/mean_return', 'se/win_rate',
                'se/timeout_rate', 'se/wipe_rate']:
        exp.append(float(np.mean([r[key] for r in se_late])))
    check(f'5.2 {a}', 11, i, exp)

PAIRS = [('A', 'B'), ('A', 'C'), ('A', 'D'), ('A', 'E'), ('B', 'C'), ('B', 'D'), ('B', 'E'),
         ('C', 'D'), ('C', 'E'), ('D', 'E')]
K = {'A': 'indep', 'B': 'single', 'C': 'C', 'D': 'D', 'E': 'E'}
for i, (a, b) in enumerate(PAIRS):
    x = [r for r in EVAL[K[a]][0] if 2500000 <= r['t_env'] < 3000000]
    y = [r for r in EVAL[K[b]][0] if 2500000 <= r['t_env'] < 3000000]
    wx = np.array([r['evaluation/win_rate'] for r in x])
    nx = np.array([float(r.get('evaluation/n_episodes', 32) or 32) for r in x])
    wy = np.array([r['evaluation/win_rate'] for r in y])
    ny = np.array([float(r.get('evaluation/n_episodes', 32) or 32) for r in y])
    mx, my = float((wx * nx).sum() / nx.sum()), float((wy * ny).sum() / ny.sum())
    se = float(np.sqrt(mx * (1 - mx) / nx.sum() + my * (1 - my) / ny.sum()))
    check(f'5.3 {a}-{b}', 12, i, [mx - my, se, (mx - my) / se])

HARV = {}
for key, path in [('A', 'checkpoints/se_exp_indep_3s/seed1/harvest.pkl'),
                  ('B', 'checkpoints/se_exp_single_harvest_3s/seed1/harvest.pkl')]:
    d = pickle.load(open(path, 'rb'))
    rec = d['records']
    over = np.array([r['score']['overestimation'] for r in rec])
    ret = np.array([r['score']['return'] for r in rec])
    lens = np.array([r['score']['length'] for r in rec])
    out = [r['score']['outcome'] for r in rec]
    fin = np.isfinite(over)
    mo, mr = float(np.median(over[fin])), float(np.median(ret))
    HARV[key] = dict(d=d, over=over, ret=ret, lens=lens, out=out,
                     corr=fin & (over >= mo) & (ret <= mr), mo=mo, mr=mr, fin=fin)

ROWS61 = [lambda h: float(h['d']['seen']),
          lambda h: float(len(h['over'])),
          lambda h: h['mo'],
          lambda h: float(h['over'][h['fin']].mean()),
          lambda h: float(np.percentile(h['over'][h['fin']], 25)),
          lambda h: float(np.percentile(h['over'][h['fin']], 75)),
          lambda h: float(h['over'][h['fin']].max()),
          lambda h: h['mr'],
          lambda h: float(h['ret'].mean()),
          lambda h: float(h['ret'].min()),
          lambda h: float(h['ret'].max()),
          lambda h: float(h['lens'].mean())]
for i, fn in enumerate(ROWS61):
    check(f'6.1 row{i}', 13, i, [fn(HARV['A']), fn(HARV['B'])], tol=0.05)
for i, o in enumerate(['win', 'timeout', 'wipe']):
    check(f'6.1 outcome {o}', 13, 12 + i,
          [float(HARV['A']['out'].count(o)), float(HARV['B']['out'].count(o))])


def sub_stats(h, mask):
    o = [h['out'][i] for i in np.where(mask)[0]]
    return [float(mask.sum()), float(mask.sum() / len(h['over']) * 100),
            float(h['over'][mask].mean()), float(np.median(h['over'][mask])),
            float(h['ret'][mask].mean()), float(np.median(h['ret'][mask])),
            float(h['lens'][mask].mean()),
            float(o.count('win')), float(o.count('timeout')), float(o.count('wipe'))]


for blk, sel_mask in [(14, 'corr'), (15, 'other')]:
    allvals = {}
    for key in ['A', 'B']:
        h = HARV[key]
        mask = h['corr'] if sel_mask == 'corr' else (h['fin'] & ~h['corr'])
        allvals[key] = sub_stats(h, mask)
    for i in range(len(allvals['A'])):
        check(f'6.2/6.3 {sel_mask} row{i}', blk, i, [allvals['A'][i], allvals['B'][i]])

late_win, qb = [], []
for a in ARMS:
    late = [r for r in EVAL[a][0] if 2500000 <= r['t_env'] < 3000000]
    wr = np.array([r['evaluation/win_rate'] for r in late])
    ne = np.array([float(r.get('evaluation/n_episodes', 32) or 32) for r in late])
    late_win.append(float((wr * ne).sum() / ne.sum()))
    qb.append(float(np.nanmean([r['evaluation/q_bias'] for r in late])))
for i, x in enumerate([np.array(qb),
                       np.array([inv(a, 'final')['pool'] for a in ARMS]),
                       np.array([inv(a, 'final')['long'] for a in ARMS]),
                       np.array([inv(a, 'final')['top'] for a in ARMS])]):
    sp = st.spearmanr(x, np.array(late_win))
    check(f'7 corr{i}', 16, i, [float(np.corrcoef(x, np.array(late_win))[0, 1]), float(sp.statistic), float(sp.pvalue)], tol=1.5e-3)

print(f'checked {checked} numbers')
if errors:
    print('MISMATCHES:')
    for e in errors:
        print(' ', e)
else:
    print('OK: every number in the document matches the recomputed values')
