# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DAMT-QMIX: Dual-level Adaptive Margin Transfer QMIX.

The offline-to-online transfer moves the *margin* of the offline preference --
how far the teacher separated its favourite action from its runner-up -- into
the online network, instead of moving the offline ordering itself as DSKT-QMIX
does.  The two algorithms therefore disagree about what a live policy should
inherit from a stale one: DSKT inherits the ranking, DAMT inherits the
confidence with which that ranking was held.
"""

from damt.learner import DAMTLearner

__all__ = ["DAMTLearner"]
