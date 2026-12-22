"""Composable view acquisition and anomaly detection interfaces."""
from .api import Action, Budget, Context, Detector, Observation, Policy, Prediction, Step
from .env import ActiveEnv

__all__ = ["Action", "Budget", "Context", "Detector", "Observation", "Policy",
           "Prediction", "Step", "ActiveEnv"]


def evaluate(*args, **kwargs):
    """Lazy entry point so plugin definitions never load a simulator or checkpoint."""
    from .benchmark import evaluate as run
    return run(*args, **kwargs)


__all__.append("evaluate")
