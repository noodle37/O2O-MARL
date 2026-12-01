"""Offline-preference validity under a changed teammate policy.

Experiment code for: does the action preference an agent learned offline still
help the *current* team once the teammates' policy has changed?

The package is deliberately small and self-contained:

``env``      building and relaunching SMAC episodes
``policy``   several frozen agent networks used side by side in one episode
``collect``  running an episode and archiving the states worth measuring
``replay``   re-running an archived state with one thing changed
"""

from prefval.env import close_env, make_env, relaunch
from prefval.policy import PolicyBank, load_agent_net
from prefval.collect import collect_episode, probe_positions
from prefval.replay import run_branch, discounted_from

__all__ = [
    "close_env",
    "make_env",
    "relaunch",
    "PolicyBank",
    "load_agent_net",
    "collect_episode",
    "probe_positions",
    "run_branch",
    "discounted_from",
]
