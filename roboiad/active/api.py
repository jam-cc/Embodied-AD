"""Public plugin contracts. Only these records cross the evaluator/algorithm boundary."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Budget:
    views: int = 16
    attempts: int = 48
    distance_m: float | None = None
    rotation_rad: float | None = None
    joint_rad: float | None = None
    time_s: float | None = None

    def __post_init__(self):
        for key, v in vars(self).items():
            if key in ("views", "attempts"):
                if type(v) is not int or v < 0:
                    raise ValueError(key)
            elif v is not None and (not np.isfinite(v) or v < 0):
                raise ValueError(key)


@dataclass(frozen=True)
class Context:
    category: str
    seed: int
    K: np.ndarray
    poses: tuple[np.ndarray, ...]  # public, normal-training camera menu, OpenGL c2w
    mode: str
    silhouette: bool
    initial_joints: np.ndarray | None = None
    joint_limits: np.ndarray | None = None


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    K: np.ndarray
    c2w: np.ndarray                 # achieved OpenGL c2w
    requested: np.ndarray
    silhouette: np.ndarray | None  # privileged opt-in, never GT
    joints: np.ndarray | None = None


@dataclass(frozen=True)
class Prediction:
    score: float
    heatmap: np.ndarray | None = None  # H x W on the original RGB frame
    z: float | None = None             # optional normal-calibrated score


@dataclass(frozen=True)
class Action:
    target: int | np.ndarray           # menu index, 4x4 OpenGL c2w in metres, or 7 Panda joint angles in radians
    refine: bool = False


@dataclass(frozen=True)
class Step:
    status: str
    observation: Observation | None
    prediction: Prediction | None
    remaining: Budget
    action: Action


class Policy(Protocol):
    def reset(self, context: Context) -> None: ...
    def act(self, history: tuple[Step, ...], remaining: Budget) -> Action | None: ...


class Detector(Protocol):
    def reset(self, context: Context) -> None: ...
    def predict(self, observation: Observation) -> Prediction: ...
