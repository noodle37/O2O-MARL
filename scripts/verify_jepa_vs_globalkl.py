"""JEPA vs GlobalKL-only: paired statistics on the online evaluation curves."""
import json
import numpy as np
from scipy import stats as st


def evals(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if 'evaluation/win_rate' in d:
            out.setdefault(d['t_env'], d)
    return sorted(out.values(), key=lambda d: d['t_env'])


J = evals('logs/jepa_5m_vs_6m/online.jsonl')
G = evals('logs/online_20261207/globalkl_5m_vs_6m/online.jsonl')
jw = np.array([d['evaluation/win_rate'] for d in J])
gw = np.array([d['evaluation/win_rate'] for d in G])
print(f'eval points: JEPA={len(J)} GlobalKL={len(G)}')
print(f'全程均值: JEPA={jw.mean():.4f}  GlobalKL={gw.mean():.4f}  差={jw.mean()-gw.mean():+.4f}')
for k in (30, 50, 100):
    d = jw[-k:] - gw[-k:]
    t = st.ttest_rel(jw[-k:], gw[-k:])
    w_p = st.wilcoxon(jw[-k:], gw[-k:]) if np.any(d != 0) else None
    print(f'  末 {k:3d} 点: 差均值={d.mean():+.4f} 中位={np.median(d):+.4f} 标准误={d.std(ddof=1)/np.sqrt(k):.4f} '
          f'正/负/平={int((d>0).sum())}/{int((d<0).sum())}/{int((d==0).sum())} '
          f'配对t={t.statistic:+.2f}(p={t.pvalue:.3f})'
          + (f' wilcoxon p={w_p.pvalue:.3f}' if w_p else ''))

print()
print('每评测点 32 局，单点胜率的标准误：')
for p in (0.12, 0.30, 0.50, 0.65):
    print(f'   p={p:.2f} -> se={np.sqrt(p*(1-p)/32):.4f}')
print()
print('若把末 30 个评测点各自当作 32 局样本合计（960 局）:')
for name, arr in [('JEPA', jw[-30:]), ('GlobalKL', gw[-30:])]:
    p = arr.mean()
    print(f'   {name}: 胜率={p:.4f}  合计局数=960  se={np.sqrt(p*(1-p)/960):.4f}')
pj, pg = jw[-30:].mean(), gw[-30:].mean()
se = np.sqrt(pj * (1 - pj) / 960 + pg * (1 - pg) / 960)
print(f'   两者差 {pj-pg:+.4f}  se={se:.4f}  z={(pj-pg)/se:+.2f}')
