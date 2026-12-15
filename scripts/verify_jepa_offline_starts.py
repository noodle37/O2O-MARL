"""Same-protocol (640 episodes, env seed 1) comparison of the two offline starting checkpoints."""
import json
import numpy as np
from scipy import stats as st

J = 'checkpoints/jepa_5m_vs_6m/seed1/offline/eval640/ovmse_paper_seed1_final.jsonl'
G = 'checkpoints/cfcql_offline_rerun_20261207/eval640/5m_vs_6m_final.jsonl'
GB = 'checkpoints/cfcql_offline_rerun_20261207/eval640/5m_vs_6m_best.jsonl'


def load(path):
    chunks, summary = [], None
    for line in open(path):
        d = json.loads(line)
        if 'checkpoint' in d:
            summary = d
        else:
            chunks.append(d)
    return chunks, summary


for name, path in [('JEPA 起点 (1M)', J), ('基线起点 final (10M)', G), ('基线起点 best (10M)', GB)]:
    chunks, summary = load(path)
    cw = np.array([c['chunk_win_rate'] for c in chunks])
    qb = np.array([c['chunk_q_bias'] for c in chunks if c['chunk_q_bias'] is not None])
    ret = np.array([c['chunk_mean_return'] for c in chunks])
    print(f'-- {name}  ckpt_t_env={summary["ckpt_t_env"]}  episodes={summary["episodes"]}')
    print(f'   win_rate={summary["win_rate"]:.4f}  CI95=[{summary["win_rate_ci95"][0]:.4f}, {summary["win_rate_ci95"][1]:.4f}]  mean_return={summary["mean_return"]:.3f}')
    print(f'   chunk 级: win 均值={cw.mean():.4f}  q_bias 均值={qb.mean():.3f} 中位={np.median(qb):.3f}  return 均值={ret.mean():.3f}')

jc, js = load(J)
gc, gs = load(G)
jw = np.array([c['chunk_win_rate'] for c in jc])
gw = np.array([c['chunk_win_rate'] for c in gc])
print()
print('### 配对比较（同一 env seed 1、同一 640 个场景、同 20 个 chunk）')
d = gw - jw
print(f'   逐块胜率差（基线−JEPA）: 均值={d.mean():+.4f} 中位={np.median(d):+.4f} 标准误={d.std(ddof=1)/np.sqrt(len(d)):.4f}')
print(f'   正块={int((d>0).sum())}/20  负块={int((d<0).sum())}/20  平块={int((d==0).sum())}/20')
t = st.ttest_rel(gw, jw)
print(f'   配对 t={t.statistic:+.2f}  p={t.pvalue:.4f}')
try:
    w_p = st.wilcoxon(gw, jw)
    print(f'   Wilcoxon p={w_p.pvalue:.4f}')
except Exception as e:
    print('   Wilcoxon:', e)
p1, p2 = js['win_rate'], gs['win_rate']
n1, n2 = js['episodes'], gs['episodes']
p = (p1 * n1 + p2 * n2) / (n1 + n2)
se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
print(f'   非配对（640 局各自汇总）: 基线={p2:.4f} JEPA={p1:.4f} 差={p2-p1:+.4f} se={se:.4f} z={(p2-p1)/se:+.2f} p={2*(1-st.norm.cdf(abs((p2-p1)/se))):.4f}')
print(f'   CI95 重叠区间: [{max(js["win_rate_ci95"][0], gs["win_rate_ci95"][0]):.4f}, {min(js["win_rate_ci95"][1], gs["win_rate_ci95"][1]):.4f}]')
