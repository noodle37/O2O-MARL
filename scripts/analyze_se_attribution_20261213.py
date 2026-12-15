import json, os
from collections import defaultdict

RUNS = {
    ("3s", "global"): "checkpoints/sage_val_global_3s_vs_5z/seed1/online.jsonl",
    ("3s", "se"): "checkpoints/sage_val_global_se_3s_vs_5z/seed1/online.jsonl",
    ("5m", "global"): "checkpoints/sage_val_global_5m_vs_6m/seed1/online.jsonl",
    ("5m", "se"): "checkpoints/sage_val_global_se_5m_vs_6m/seed1/online.jsonl",
    ("6h", "global"): "checkpoints/sage_val_global_6h_vs_8z/seed1/online.jsonl",
    ("6h", "se"): "checkpoints/sage_val_global_se_6h_vs_8z/seed1/online.jsonl",
    ("5m", "none"): "checkpoints/sage_val_none_5m_vs_6m/seed1/online.jsonl",
    ("6h", "none"): "checkpoints/sage_val_none_6h_vs_8z/seed1/online.jsonl",
    ("3s", "ovm"): "checkpoints/ovmse_online_3s_vs_5z/seed1/online.jsonl",
}

def load(path):
    evals, trains = {}, []
    for line in open(path):
        d = json.loads(line)
        if "evaluation/win_rate" in d:
            t = d["t_env"]
            if t not in evals:
                evals[t] = d
        elif "sage/td_loss" in d:
            trains.append(d)
    return sorted(evals.values(), key=lambda d: d["t_env"]), trains

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")

def win_rows(evals, lo, hi):
    return [d for d in evals if lo <= d["t_env"] < hi]

def g(d, k):
    return d.get(k)

data = {}
for key, path in RUNS.items():
    if os.path.exists(path):
        data[key] = load(path)
    else:
        print("MISSING", key, path)

print("=== 0.5M window win_rate (global / se / none / ovm) ===")
for m in ["3s", "5m", "6h"]:
    print(f"-- {m} --")
    arms = [a for a in ["global", "se", "none", "ovm"] if (m, a) in data]
    hdr = "window      " + "".join(f"{a:>10}" for a in arms)
    print(hdr)
    for w in range(6):
        lo, hi = w * 500000, (w + 1) * 500000
        cells = []
        for a in arms:
            rows = win_rows(data[(m, a)][0], lo, hi)
            cells.append(f"{mean([g(d,'evaluation/win_rate') for d in rows]):10.4f}" if rows else f"{'-':>10}")
        print(f"{lo/1e6:.1f}-{hi/1e6:.1f}M  " + "".join(cells))
    for a in arms:
        ev = data[(m, a)][0]
        last = ev[-1]["t_env"]
        print(f"  {a}: end t_env={last:.0f}, n_eval={len(ev)}, t0 win={ev[0]['evaluation/win_rate']:.4f}")

print()
print("=== 3s pair: 0.25M bins, eval diagnostics ===")
keys = [
    ("win", "evaluation/win_rate"),
    ("ret", "evaluation/mean_episode_return"),
    ("minret", "evaluation/min_episode_return"),
    ("qbias", "evaluation/q_bias"),
    ("over", "evaluation/q_overestimate_rate"),
    ("jmatch", "evaluation/joint_action_match_rate"),
    ("disagr", "evaluation/greedy_action_disagree_rate"),
    ("live-off", "evaluation/live_minus_offline_q"),
    ("qtau", "evaluation/q_kendall_tau"),
]
for a in ["global", "se"]:
    ev = data[("3s", a)][0]
    print(f"-- 3s {a} --")
    print("bin        " + "".join(f"{n:>9}" for n, _ in keys))
    for w in range(10):
        lo, hi = w * 250000, (w + 1) * 250000
        rows = win_rows(ev, lo, hi)
        if not rows:
            continue
        cells = "".join(f"{mean([g(d,k) for d in rows]):9.3f}" for _, k in keys)
        print(f"{lo/1e6:.2f}-{hi/1e6:.2f}  " + cells)

print()
print("=== 3s pair: train rows (td_loss, prot_kl, eta, ratio, offline_frac) ===")
for a in ["global", "se"]:
    tr = data[("3s", a)][1]
    print(f"-- 3s {a} --  n_train_rows={len(tr)}")
    print("t_env      td_loss   prot_kl      eta   eta*kl/td  off_frac  env_gain")
    for d in tr:
        td = g(d, "sage/td_loss"); kl = g(d, "sage/protection_kl"); eta = g(d, "sage/protection_weight")
        of = g(d, "sage/offline_fraction"); eg = g(d, "sage/envelope_gain")
        ratio = eta * kl / td if td else float("nan")
        print(f"{d['t_env']:9.0f}  {td:8.4f}  {kl:8.4f}  {eta:7.4f}  {ratio:9.4f}  {of:8.3f}  {eg:8.3f}")

print()
print("=== 3s pair: first 15 evals (early dynamics, eps decay 0-100k) ===")
for a in ["global", "se"]:
    ev = data[("3s", a)][0]
    print(f"-- 3s {a} --")
    for d in ev[:15]:
        print(f"t={d['t_env']:8.0f} win={d['evaluation/win_rate']:.4f} ret={d['evaluation/mean_episode_return']:6.2f} "
              f"qbias={g(d,'evaluation/q_bias'):.3f} jmatch={g(d,'evaluation/joint_action_match_rate'):.3f} "
              f"disagr={g(d,'evaluation/greedy_action_disagree_rate'):.3f}")

print()
print("=== 5m/6h pairs: late 2.5-3M diagnostics (global vs se vs none) ===")
for m in ["5m", "6h"]:
    for a in ["global", "se", "none"]:
        if (m, a) not in data:
            continue
        ev = data[(m, a)][0]
        rows = win_rows(ev, 2500000, 3000001)
        if not rows:
            rows = ev[-30:]
        vals = {n: mean([g(d, k) for d in rows]) for n, k in keys}
        tr = data[(m, a)][1]
        trl = [d for d in tr if d["t_env"] >= 2500000] or tr[-5:]
        td = mean([g(d, "sage/td_loss") for d in trl])
        kl = mean([g(d, "sage/protection_kl") for d in trl])
        eta = mean([g(d, "sage/protection_weight") for d in trl])
        print(f"{m} {a:7s} " + " ".join(f"{n}={v:.3f}" for n, v in vals.items())
              + f" | td={td:.4f} kl={kl:.4f} eta={eta:.4f} ratio={eta*kl/td if td else 0:.4f}")

print()
print("=== 5m/6h pairs: 0.25M bins win + jmatch + disagree (divergence check) ===")
for m in ["5m", "6h"]:
    for a in ["global", "se"]:
        ev = data[(m, a)][0]
        print(f"-- {m} {a} --")
        out = []
        for w in range(12):
            lo, hi = w * 250000, (w + 1) * 250000
            rows = win_rows(ev, lo, hi)
            if not rows:
                continue
            out.append(f"{lo/1e6:.2f}: w={mean([g(d,'evaluation/win_rate') for d in rows]):.3f} "
                       f"jm={mean([g(d,'evaluation/joint_action_match_rate') for d in rows]):.3f} "
                       f"da={mean([g(d,'evaluation/greedy_action_disagree_rate') for d in rows]):.3f} "
                       f"qb={mean([g(d,'evaluation/q_bias') for d in rows]):.2f}")
        print("  " + " | ".join(out))
