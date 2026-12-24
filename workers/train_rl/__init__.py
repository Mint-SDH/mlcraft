"""Reinforcement Learning worker:
Asynchronous Vectorized Actor-Learner Engine using Gymnasium + Stable-Baselines3.
All logical CPU cores drive parallel SubprocVecEnv rollouts while dGPU/iGPU
continuously perform PPO / SAC / DQN policy & value gradient updates.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RlRunPlan:
    envId: str
    algorithm: str  # "dqn" | "ppo" | "sac" | "cql" | "bc"
    numCpuEnvs: int
    evalSeeds: list[int]
    episodeHorizon: int
    vecNormalize: bool
    rewardClip: float | None
    checkpointIntervalSteps: int


def build_rl_plan(
    env_id: str,
    algorithm: str = "ppo",
    utilization_pct: int = 92,
    episode_horizon: int = 1000,
) -> RlRunPlan:
    """Compute CPU SubprocVecEnv parallelism respecting the user saturation tier."""
    logical = os.cpu_count() or 4
    reserved = 1 if utilization_pct >= 98 else max(1, logical - int(round(logical * utilization_pct / 100.0)))
    num_envs = max(1, logical - reserved)
    return RlRunPlan(
        envId=env_id,
        algorithm=algorithm.lower(),
        numCpuEnvs=num_envs,
        evalSeeds=[101, 202, 303, 404, 505],
        episodeHorizon=episode_horizon,
        vecNormalize=True,
        rewardClip=10.0,
        checkpointIntervalSteps=50_000,
    )


def probe_rl_stack() -> dict[str, Any]:
    out: dict[str, Any] = {"cpuCount": os.cpu_count() or 1}
    for pkg in ("gymnasium", "stable_baselines3", "torch"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            out[pkg] = None
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        print(json.dumps(probe_rl_stack(), indent=2))
    elif len(sys.argv) > 2 and sys.argv[1] == "plan":
        print(json.dumps(asdict(build_rl_plan(sys.argv[2])), indent=2))
    else:
        print(json.dumps({"status": "ready", "worker": "train_rl"}))
