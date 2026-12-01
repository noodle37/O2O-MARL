# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DARE: sample-level constraint relaxation for offline-to-online MARL.

Two independent DARE implementations live in this package and share the
``dare.exchange`` module:

* the learner flavour (``dare.learner.DareLearner``), which reuses the
  posterior-induced balanced exchange in ``dare.exchange``; and
* the controller flavour (``dare.controller.DareController``), which applies
  the exchange rule of Sec. 5 of arXiv:2511.03828 ("From Static Constraints to
  Dynamic Adaptation: Sample-Level Constraint Relaxation for Offline-to-Online
  Reinforcement Learning") to the discrete multi-agent setting of this
  repository.
"""

from dare.behaviour import BehaviourDeviation, ensure_behaviour_reference
from dare.controller import DARE_MODES, DareController
from dare.exchange import (
    ExchangeParams,
    ExchangeStatistics,
    balanced_exchange_roles,
    build_exchange_permutation,
    posterior_thresholds,
    select_exchange_candidates,
)
from dare.learner import DareLearner

__all__ = [
    "BehaviourDeviation",
    "DARE_MODES",
    "DareController",
    "DareLearner",
    "ExchangeParams",
    "ExchangeStatistics",
    "balanced_exchange_roles",
    "build_exchange_permutation",
    "ensure_behaviour_reference",
    "posterior_thresholds",
    "select_exchange_candidates",
]
