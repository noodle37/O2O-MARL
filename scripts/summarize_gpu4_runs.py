#!/usr/bin/env python3
'''Summarise the GPU 4 experiment runs for 3s_vs_5z and 5m_vs_6m.

Collects every arm that was executed on CUDA_VISIBLE_DEVICES=4 and reports,
for each arm and seed:

* the greedy evaluation curve (evaluation/win_rate) with its first, best and
  last value, the budget normalised area of the curve and the share of the
  evaluation points that stay at or above the first value;
* the mean win rate over the first and over the second half of the budget;
* the exploration statistics the arm records (explore/*);
* the paired differences against the reference arm of the same series.

Usage:
  python scripts/summarize_gpu4_runs.py --root checkpoints --out logs/gpu4_summary
'''

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

WIN = 'evaluation/win_rate'
NL = chr(10)

# series | arm | map | seed | directory under the checkpoint root | log file
ARMS: List[Tuple[str, str, str, int, str, str]] = [
    ('cfcql_offline', 'cfcql_offline_3s_vs_5z', '3s_vs_5z', 1, 'cfcql_offline_3s_vs_5z', 'offline.jsonl'),
    ('cfcql_offline', 'cfcql_offline_5m_vs_6m', '5m_vs_6m', 1, 'cfcql_offline_5m_vs_6m', 'offline.jsonl'),
    ('cfcql_online', 'cfcql_online_3s_vs_5z', '3s_vs_5z', 1, 'cfcql_online_3s_vs_5z', 'online.jsonl'),
    ('cfcql_online', 'cfcql_online_5m_vs_6m', '5m_vs_6m', 1, 'cfcql_online_5m_vs_6m', 'online.jsonl'),
    ('exp3', 'exp3_pairing_3s_vs_5z', '3s_vs_5z', 1, 'exp3_pairing_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_pairing_3s_vs_5z', '3s_vs_5z', 2, 'exp3_pairing_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_shuffle_3s_vs_5z', '3s_vs_5z', 1, 'exp3_shuffle_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_shuffle_3s_vs_5z', '3s_vs_5z', 2, 'exp3_shuffle_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_base_3s_vs_5z', '3s_vs_5z', 1, 'exp3_base_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_base_3s_vs_5z', '3s_vs_5z', 2, 'exp3_base_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_kl_uniform_3s_vs_5z', '3s_vs_5z', 1, 'exp3_kl_uniform_3s_vs_5z', 'online.jsonl'),
    ('exp3', 'exp3_kl_none_3s_vs_5z', '3s_vs_5z', 1, 'exp3_kl_none_3s_vs_5z', 'online.jsonl'),
    ('joint', 'joint_3s_vs_5z', '3s_vs_5z', 1, 'joint_3s_vs_5z', 'online.jsonl'),
    ('joint', 'joint_3s_vs_5z', '3s_vs_5z', 2, 'joint_3s_vs_5z', 'online.jsonl'),
    ('joint', 'joint_5m_vs_6m', '5m_vs_6m', 1, 'joint_5m_vs_6m', 'online.jsonl'),
    ('joint', 'uniform_5m_vs_6m', '5m_vs_6m', 1, 'uniform_5m_vs_6m', 'online.jsonl'),
]


# explicit pairs (arm, reference, map) compared on the same map and seed
PAIRS: List[Tuple[str, str, str]] = [
    ('exp3_pairing_3s_vs_5z', 'exp3_base_3s_vs_5z', '3s_vs_5z'),
    ('exp3_shuffle_3s_vs_5z', 'exp3_base_3s_vs_5z', '3s_vs_5z'),
    ('exp3_kl_uniform_3s_vs_5z', 'exp3_base_3s_vs_5z', '3s_vs_5z'),
    ('exp3_kl_none_3s_vs_5z', 'exp3_base_3s_vs_5z', '3s_vs_5z'),
    ('exp3_pairing_3s_vs_5z', 'exp3_shuffle_3s_vs_5z', '3s_vs_5z'),
    ('joint_3s_vs_5z', 'exp3_base_3s_vs_5z', '3s_vs_5z'),
    ('joint_5m_vs_6m', 'uniform_5m_vs_6m', '5m_vs_6m'),
]

SCALAR_KEYS = [
    'sage/protection_kl_global',
    'sage/protection_kl',
    'sage/protection_weight',
    'sage/offline_fraction',
    'sage/replay_offline_fraction',
    'sage/lambda_total',
    'sage/td_loss',
    'evaluation/q_kendall_tau',
    'evaluation/q_bias',
    'evaluation/greedy_action_disagree_rate',
    'evaluation/joint_action_match_rate',
]


def load_rows(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def curve(rows: List[dict], metric: str = WIN) -> Tuple[np.ndarray, np.ndarray]:
    times, values = [], []
    for row in rows:
        if metric not in row:
            continue
        times.append(float(row.get('t_env', 0.0)))
        values.append(float(row[metric]))
    order = np.argsort(np.asarray(times), kind='stable')
    t = np.asarray(times, dtype=np.float64)[order]
    v = np.asarray(values, dtype=np.float64)[order]
    if t.size == 0:
        return t, v
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], v[keep]


def normalised_area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float('nan')
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return float('nan')
    trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return float(trapz(v, t) / span)


def mean_in_window(t: np.ndarray, v: np.ndarray, lo: float, hi: float) -> float:
    mask = (t >= lo) & (t <= hi)
    if not bool(mask.any()):
        return float('nan')
    return float(v[mask].mean())


def explore_means(rows: List[dict]) -> Dict[str, float]:
    sums: Dict[str, float] = {}
    count = 0
    for row in rows:
        keys = [k for k in row if k.startswith('explore/')]
        if not keys:
            continue
        count += 1
        for key in keys:
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            sums[key] = sums.get(key, 0.0) + float(value)
    if count == 0:
        return {}
    return {key: value / count for key, value in sums.items()}


def scalar_means(rows: List[dict]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in SCALAR_KEYS:
        values = [float(r[key]) for r in rows if key in r and isinstance(r[key], (int, float))]
        if values:
            out[key] = float(np.mean(values))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='checkpoints')
    parser.add_argument('--out', default='logs/gpu4_summary')
    parser.add_argument('--metric', default=WIN)
    args = parser.parse_args()

    curves: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
    explore: Dict[Tuple[str, int], Dict[str, float]] = {}
    scalars: Dict[Tuple[str, int], Dict[str, float]] = {}
    missing: List[str] = []

    for series, arm, map_name, seed, directory, log_name in ARMS:
        path = os.path.join(args.root, directory, 'seed%d' % seed, log_name)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        rows = load_rows(path)
        t, v = curve(rows, args.metric)
        if t.size < 2:
            missing.append(path)
            continue
        curves[(arm, seed)] = (t, v)
        explore[(arm, seed)] = explore_means(rows)
        scalars[(arm, seed)] = scalar_means(rows)

    common: Dict[str, int] = {}
    for series, arm, _map, seed, _dir, _log in ARMS:
        key = (arm, seed)
        if key not in curves:
            continue
        common[series] = min(common.get(series, 10 ** 9), int(curves[key][0].size))

    per_arm: Dict[str, Dict[str, Dict[str, float]]] = {}
    for series, arm, map_name, seed, _dir, _log in ARMS:
        key = (arm, seed)
        if key not in curves:
            continue
        n = common[series]
        t, v = curves[key]
        tc, vc = t[:n], v[:n]
        half = float(t[-1]) / 2.0
        best_idx = int(np.argmax(v))
        entry = {
            'map': map_name,
            'series': series,
            'points': int(t.size),
            'paired_points': int(n),
            't_end': float(t[-1]),
            'start': float(v[0]),
            'best': float(v[best_idx]),
            'best_t_env': float(t[best_idx]),
            'last': float(v[-1]),
            'area': normalised_area(tc, vc),
            'first_half_mean': mean_in_window(t, v, 0.0, half),
            'second_half_mean': mean_in_window(t, v, half, float(t[-1])),
            'reach_first': float((v >= v[0]).mean()),
            'win_rate_mean': float(v.mean()),
        }
        per_arm.setdefault(arm, {})[str(seed)] = entry

    report: Dict[str, object] = {
        'metric': args.metric,
        'common_points': common,
        'per_arm': per_arm,
        'explore': {'%s/seed%s' % (a, s): explore[(a, s)] for (a, s) in explore},
        'scalars': {'%s/seed%s' % (a, s): scalars[(a, s)] for (a, s) in scalars},
        'paired': {},
        'missing': missing,
    }

    lines: List[str] = []
    lines.append('metric: %s' % args.metric)
    lines.append('common evaluation points per series: %s' % json.dumps(common, sort_keys=True))
    lines.append('')
    lines.append('%-26s%10s%5s%6s%9s%8s%8s%8s%9s%9s%9s%9s' % (
        'arm', 'map', 'seed', 'pts', 't_end', 'start', 'best', 'last', 'area',
        'half1', 'half2', 'reach'))
    for series, arm, map_name, seed, _dir, _log in ARMS:
        key = (arm, seed)
        if key not in curves or str(seed) not in per_arm.get(arm, {}):
            continue
        e = per_arm[arm][str(seed)]
        lines.append(
            '%-26s%10s%5d%6d%9.0f%8.4f%8.4f%8.4f%9.4f%9.4f%9.4f%9.3f' % (
                arm, map_name, seed, e['points'], e['t_end'], e['start'], e['best'],
                e['last'], e['area'], e['first_half_mean'], e['second_half_mean'],
                e['reach_first']))
    lines.append('')
    lines.append('paired differences (same map, same seed, paired evaluation index)')
    for arm, ref, map_name in PAIRS:
        seeds = sorted(
            int(s) for s in per_arm.get(arm, {}) if s in per_arm.get(ref, {})
            and per_arm[arm][s]['map'] == map_name)
        if not seeds:
            continue
        rows = []
        for seed in seeds:
            ta, va = curves[(arm, seed)]
            tb, vb = curves[(ref, seed)]
            n = min(ta.size, tb.size)
            d = va[:n] - vb[:n]
            rows.append({
                'seed': seed,
                'points': int(n),
                'win_diff_mean': float(d.mean()),
                'win_diff_last': float(va[n - 1] - vb[n - 1]),
                'win_diff_best': float(va[:n].max() - vb[:n].max()),
                'area_diff': per_arm[arm][str(seed)]['area'] - per_arm[ref][str(seed)]['area'],
                'wins_a': int((d > 0).sum()),
                'wins_b': int((d < 0).sum()),
                'ties': int((d == 0).sum()),
            })
        report['paired'].setdefault(map_name, {})['%s-%s' % (arm, ref)] = {
            'arm': arm,
            'reference': ref,
            'seeds': rows,
            'win_diff_mean_of_means': float(np.mean([r['win_diff_mean'] for r in rows])),
        }
        detail = ', '.join(
            'seed%d: mean %+.4f (last %+.4f, best %+.4f, area %+.4f, %d/%d/%d)'
            % (r['seed'], r['win_diff_mean'], r['win_diff_last'], r['win_diff_best'],
               r['area_diff'], r['wins_a'], r['wins_b'], r['ties'])
            for r in rows)
        lines.append('%-12s %s - %s | %s' % (map_name, arm, ref, detail))

    lines.append('')
    lines.append('exploration statistics (mean over the recorded windows)')
    for (arm, seed), stats in explore.items():
        if not stats:
            continue
        lines.append('%-26s seed%d' % (arm, seed))
        for key in sorted(stats):
            lines.append('    %-34s %10.4f' % (key, stats[key]))

    lines.append('')
    lines.append('scalar diagnostics (mean over the recorded rows)')
    for (arm, seed), stats in scalars.items():
        if not stats:
            continue
        lines.append('%-26s seed%d' % (arm, seed))
        for key in sorted(stats):
            lines.append('    %-34s %10.4f' % (key, stats[key]))

    text = NL.join(lines) + NL
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'gpu4_summary.txt'), 'w', encoding='utf-8') as handle:
        handle.write(text)
    with open(os.path.join(args.out, 'gpu4_summary.json'), 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, default=float)
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
