import json, os, glob, re
import numpy as np

ARMS = ["indep", "single", "C", "D", "single_harvest", "E"]
DIRS = {a: f"checkpoints/se_exp_{a}_3s/seed1/online.jsonl" for a in ARMS}

def load(a):
    evals, se = {}, []
    if not os.path.exists(DIRS[a]):
        return [], []
    for l in open(DIRS[a]):
        d = json.loads(l)
        if "evaluation/win_rate" in d:
            t = d["t_env"]
            if t not in evals:
                evals[t] = d
        if "se/n_episodes" in d:
            if "se/td_frac_neg" in d:
                d["se/td_frac_pos"] = 1.0 - d["se/td_frac_neg"]
            se.append(d)
    return sorted(evals.values(), key=lambda d: d["t_env"]), sorted(se, key=lambda d: d["t_env"])

def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")

def win_evals(ev, lo, hi):
    return [d for d in ev if lo <= d["t_env"] < hi]

data = {a: load(a) for a in ARMS}

print("=" * 90)
print("实验一：单人(single) vs 独立(indep) 探索 —— 前 100k 步纠错经验")
print("=" * 90)
keys = [
    ("wipe", "se/wipe_rate"), ("timeout", "se/timeout_rate"), ("win", "se/win_rate"),
    ("mean_len", "se/mean_length"), ("low_ret_frac", "se/low_return_frac"),
    ("mean_ret", "se/mean_return"), ("ret_p10", "se/return_p10"),
    ("td_frac_neg", "se/td_frac_neg"), ("td_abs_neg", "se/td_mean_abs_neg"),
    ("td_frac_pos", "se/td_frac_pos"),
    ("mean_dev", "se/mean_dev"), ("overest", "se/mean_overestimation"),
]
for a in ["indep", "single"]:
    ev, se = data[a]
    early = [r for r in se if r["t_env"] <= 100000]
    print(f"\n-- {a} -- 前100k 的 se 窗口 (每窗口~400 episode):")
    print("t_env     " + "".join(f"{n:>12}" for n, _ in keys))
    for r in early:
        print(f"{int(r['t_env']):8d}  " + "".join(f"{r.get(k, float('nan')):12.3f}" for _, k in keys))
    e100 = [d for d in ev if d["t_env"] <= 100000]
    print(f"  eval q_bias(0-100k)={mean([d.get('evaluation/q_bias') for d in e100]):.3f} "
          f"over_rate={mean([d.get('evaluation/q_overestimate_rate') for d in e100]):.3f} "
          f"win={mean([d['evaluation/win_rate'] for d in e100]):.3f}")

print("\n-- Q 高估随训练 (eval, 0.5M 窗口) --")
print("window      " + "".join(f"{a+'_qb':>12}{a+'_over':>12}" for a in ["indep", "single"]))
for w in range(6):
    lo, hi = w * 500000, (w + 1) * 500000
    cells = []
    for a in ["indep", "single"]:
        rows = win_evals(data[a][0], lo, hi)
        cells.append(f"{mean([d.get('evaluation/q_bias') for d in rows]):12.3f}"
                     f"{mean([d.get('evaluation/q_overestimate_rate') for d in rows]):12.3f}")
    print(f"{lo/1e6:.1f}-{hi/1e6:.1f}  " + "".join(cells))

print("\n-- 同时偏离 agent 数 / 团灭率 / TD 正负比例 全程 (se 窗口 0.5M 聚合) --")
print("window      " + "".join(f"{a+'_dev':>11}{a+'_wipe':>11}{a+'_tdneg':>11}{a+'_tdpos':>11}" for a in ["indep", "single"]))
for w in range(6):
    lo, hi = w * 500000, (w + 1) * 500000
    cells = []
    for a in ["indep", "single"]:
        rows = [r for r in data[a][1] if lo <= r["t_env"] < hi]
        cells.append(f"{mean([r.get('se/mean_dev') for r in rows]):11.3f}"
                     f"{mean([r.get('se/wipe_rate') for r in rows]):11.3f}"
                     f"{mean([r.get('se/td_frac_neg') for r in rows]):11.3f}"
                     f"{mean([r.get('se/td_frac_pos') for r in rows]):11.3f}")
    print(f"{lo/1e6:.1f}-{hi/1e6:.1f}  " + "".join(cells))

print("\n-- B 组重跑(single_harvest) vs B 组(single) 一致性 --")
if data["single_harvest"][0]:
    print("window      single_win  sh_win   single_qb  sh_qb")
    for w in range(6):
        lo, hi = w * 500000, (w + 1) * 500000
        s = win_evals(data["single"][0], lo, hi)
        h = win_evals(data["single_harvest"][0], lo, hi)
        print(f"{lo/1e6:.1f}-{hi/1e6:.1f}  {mean([d['evaluation/win_rate'] for d in s]):10.4f}  {mean([d['evaluation/win_rate'] for d in h]):8.4f}  "
              f"{mean([d.get('evaluation/q_bias') for d in s]):9.3f}  {mean([d.get('evaluation/q_bias') for d in h]):7.3f}")
    s_map = {d["t_env"]: d for d in data["single"][0]}
    pairs = [(d, s_map[d["t_env"]]) for d in data["single_harvest"][0] if d["t_env"] in s_map]
    if pairs:
        dw = [abs(x["evaluation/win_rate"] - y["evaluation/win_rate"]) for x, y in pairs]
        dq = [abs(x.get("evaluation/q_bias", float("nan")) - y.get("evaluation/q_bias", float("nan"))) for x, y in pairs]
        print(f"matched eval points={len(pairs)}  max|dwin|={max(dw):.4f}  mean|dwin|={mean(dw):.4f}  max|dq_bias|={np.nanmax(dq):.3f}")
else:
    print("(single_harvest 日志尚不存在)")

print("\n" + "=" * 90)
print("实验二：反事实排序错误 (inversion rate = 1 - concordance)")
print("=" * 90)
def exp2(a, tag):
    p = f"logs/se_rank_inv/{a}_{tag}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    pool = d["summary"]["pooled"]
    long = d["summary"]["by_kind"]["long"]
    top = d["summary"]["by_kind"]["top"]
    return {
        "inv_pool": 1 - pool["concordance"],
        "inv_long": 1 - long["concordance"],
        "inv_top": 1 - top["concordance"],
        "ret_gap_pool": pool["median_abs_return_gap"],
        "ret_gap_long": long["median_abs_return_gap"],
        "q_gap_long": long["median_abs_q_gap"],
    }
# map intermediate files to nominal step
def steps_for(a):
    out = []
    for p in sorted(glob.glob(f"logs/se_rank_inv/{a}_t*.pt.json".replace(".pt", ""))):
        m = re.search(r"_t(\d+)\.json$", p)
        if m:
            out.append((int(m.group(1)), f"t{m.group(1)}"))
    out.sort()
    return out
print("\n-- pooled inversion rate 随训练 --")
print("nominal    " + "".join(f"{a:>15}" for a in ARMS))
nominal = [500000, 1000000, 1500000, 2000000, 2500000, 3000000]
arm_steps = {a: steps_for(a) for a in ARMS}
for i, nom in enumerate(nominal):
    cells = []
    for a in ARMS:
        st = arm_steps[a]
        if i < len(st):
            r = exp2(a, st[i][1])
            cells.append(f"{r['inv_pool']:15.3f}" if r else f"{'-':>15}")
        else:
            cells.append(f"{'-':>15}")
    print(f"{nom/1e6:.1f}M     " + "".join(cells))
print("\n-- long(rank1 vs 末位) inversion rate 随训练 --")
print("nominal    " + "".join(f"{a:>15}" for a in ARMS))
for i, nom in enumerate(nominal):
    cells = []
    for a in ARMS:
        st = arm_steps[a]
        if i < len(st):
            r = exp2(a, st[i][1])
            cells.append(f"{r['inv_long']:15.3f}" if r else f"{'-':>15}")
        else:
            cells.append(f"{'-':>15}")
    print(f"{nom/1e6:.1f}M     " + "".join(cells))
print("\n-- final: 错误决策的回报损失 / Q 差距 --")
print("arm       inv_pool  inv_long  inv_top  ret_gap_pool  ret_gap_long  q_gap_long")
for a in ARMS:
    r = exp2(a, "final")
    if r:
        print(f"{a:8s}  {r['inv_pool']:8.3f}  {r['inv_long']:8.3f}  {r['inv_top']:8.3f}"
              f"  {r['ret_gap_pool']:12.3f}  {r['ret_gap_long']:12.3f}  {r['q_gap_long']:10.3f}")

print("\n" + "=" * 90)
print("实验三：A/B/C/D 胜率与价值校准 (0.5M 窗口)")
print("=" * 90)
print("window      " + "".join(f"{a:>15}" for a in ARMS))
for w in range(6):
    lo, hi = w * 500000, (w + 1) * 500000
    cells = []
    for a in ARMS:
        rows = win_evals(data[a][0], lo, hi)
        cells.append(f"{mean([d['evaluation/win_rate'] for d in rows]):15.4f}" if rows else f"{'-':>15}")
    print(f"{lo/1e6:.1f}-{hi/1e6:.1f}  " + "".join(cells))
print("\n-- late 2.5-3M: win / q_bias / over_rate / return --")
print("arm       win     q_bias   over_rate   return   min_ret")
for a in ARMS:
    rows = win_evals(data[a][0], 2500000, 3000001)
    if not rows:
        print(f"{a:8s}  (no evals yet)")
        continue
    print(f"{a:8s}  {mean([d['evaluation/win_rate'] for d in rows]):.4f}  "
          f"{mean([d.get('evaluation/q_bias') for d in rows]):7.3f}  "
          f"{mean([d.get('evaluation/q_overestimate_rate') for d in rows]):8.3f}  "
          f"{mean([d['evaluation/mean_episode_return'] for d in rows]):7.2f}  "
          f"{mean([d.get('evaluation/min_episode_return') for d in rows]):7.2f}")
print("\n-- last30 eval mean win --")
for a in ARMS:
    ev = data[a][0]
    if not ev:
        print(f"{a:8s}  (no evals yet)")
        continue
    print(f"{a:8s}  {mean([d['evaluation/win_rate'] for d in ev[-30:]]):.4f}  (end t_env={int(ev[-1]['t_env'])})")
