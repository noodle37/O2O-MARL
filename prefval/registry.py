"""Where the trained networks of each map and arm live.

Three networks are used at the same time in one episode:

``offline``  the shared offline prior; it supplies the action preference under
             test and is also one of the teammate settings
``control``  a second archive of the *same* offline run, used as the placebo
             teammate setting: the teammates have barely changed, so whatever
             difference shows up there is measurement noise
``online``   the online network of the arm under study; it is the current team

The offline prior and the control are the same for both arms of a map, so the
only thing that differs between the arms is who the current team is.
"""

from __future__ import annotations

from typing import Dict, List

# The five online stages of the 5m_vs_6m matched-protocol run.
_STAGES_5M = ["500000", "1000000", "1500000", "2000000", "2500000", "3000000"]

# The 6h_vs_8z arms are still training while the other maps are measured, so
# the same stage names are offered there too.  Whichever stage is used, both
# arms of a map must use the same one, otherwise the two arms would not be
# talking about the same current team.
_STAGES_6H = ["500000", "1000000", "1500000", "2000000", "2500000", "3000000"]


def _stage_paths(run_dir: str) -> Dict[str, str]:
    return {f"t{s}": f"{run_dir}/periodic/ovm_diag_ckpt_t{s}.pt" for s in _STAGES_5M}


MAPS: Dict[str, Dict] = {
    "2s3z": {
        "offline": "checkpoints/ovmse_batch_20261014/2s3z_offline/ovmse_paper_seed1_best.pt",
        "control": "checkpoints/ovmse_batch_20261014/2s3z_offline/ovmse_paper_seed1.pt",
        "arms": {
            "ovmse": {
                "final": "checkpoints/ovm_diag_20261017/2s3z_on/ovmse_paper_online_ovmse_seed1.pt",
            },
            "pure_online": {
                "final": "checkpoints/ovm_diag_20261017/2s3z_off/ovmse_paper_online_full_td_seed1.pt",
            },
        },
    },
    "5m_vs_6m": {
        "offline": "checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1_best.pt",
        "control": "checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1.pt",
        "arms": {
            "ovmse": {
                "final": "checkpoints/matched_protocol_20261020/C_seed1/ovmse_paper_online_ovmse_seed1.pt",
                **_stage_paths("checkpoints/matched_protocol_20261020/C_seed1"),
            },
            "pure_online": {
                "final": "checkpoints/matched_protocol_20261020/B_seed1/uot_online_none_seed1.pt",
                **_stage_paths("checkpoints/matched_protocol_20261020/B_seed1"),
            },
        },
    },
    "6h_vs_8z": {
        "offline": "checkpoints/6h_vs_8z_road_macal_20261106/road_6h_vs_8z/seed1/offline/ovmse_paper_seed1_best.pt",
        "control": "checkpoints/6h_vs_8z_road_macal_20261106/road_6h_vs_8z/seed1/offline/ovmse_paper_seed1.pt",
        "arms": {
            "ovmse": {
                "final": "checkpoints/prefval_6h_vs_8z/ovmse/ovmse_paper_online_ovmse_seed1.pt",
                **{f"t{s}": f"checkpoints/prefval_6h_vs_8z/ovmse/periodic/ovm_diag_ckpt_t{s}.pt"
                   for s in _STAGES_6H},
            },
            "pure_online": {
                "final": "checkpoints/prefval_6h_vs_8z/pure_online/ovmse_paper_online_full_td_seed1.pt",
                **{f"t{s}": f"checkpoints/prefval_6h_vs_8z/pure_online/periodic/ovm_diag_ckpt_t{s}.pt"
                   for s in _STAGES_6H},
            },
        },
    },
}

# The teammate settings.  ``offline`` and ``control`` are the same for both
# arms; ``online`` is the arm's own current team.
SETTINGS = ("offline", "control", "online")

# The candidate actions compared at every measured moment.
CANDIDATES = ("off_greedy", "on_greedy", "off_second", "random")


def online_path(map_name: str, arm: str, version: str) -> str:
    spec = MAPS[map_name]
    if arm not in spec["arms"]:
        raise KeyError(f"unknown arm {arm!r} for {map_name}")
    stages = spec["arms"][arm]
    if version not in stages:
        raise KeyError(
            f"unknown online version {version!r} for {map_name}/{arm}; "
            f"available: {sorted(stages)}"
        )
    return stages[version]


def available_versions(map_name: str, arm: str) -> List[str]:
    return sorted(MAPS[map_name]["arms"][arm].keys())
