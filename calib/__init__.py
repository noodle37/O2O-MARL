"""Calibrated Team Reuse (CTR).

Two modules on one batch of data:

* module 1 -- calibrate the frozen offline preference under teammate
  conditions with single-step random interventions and a critic control
  variate, so a misvalued old preference can be told apart from a
  collaboration that stopped paying off;
* module 2 -- choose one shared reuse weight for the whole team from the
  joint return of the same data.
"""

from __future__ import annotations

__all__ = [
    "CriticTrainer",
    "DualTrackPolicy",
    "InterventionCollector",
    "InterventionRecord",
    "JointActionCritic",
    "MixtureRolloutPolicy",
    "TeammateCondition",
    "aggregate_by_condition",
    "build_conditions",
    "collect_team_episodes",
    "evaluate_policy",
    "evaluate_records",
    "select_reuse_weight",
    "team_score_curve",
    "teammate_effect",
    "write_report",
]

from calib.collect import collect_team_episodes, evaluate_policy
from calib.critic import CriticTrainer, JointActionCritic
from calib.estimator import (
    aggregate_by_condition,
    evaluate_records,
    select_reuse_weight,
    team_score_curve,
    teammate_effect,
)
from calib.intervention import (
    InterventionCollector,
    InterventionRecord,
    TeammateCondition,
)
from calib.policy import DualTrackPolicy, MixtureRolloutPolicy
from calib.report import write_report
from calib.runner import build_conditions, run
