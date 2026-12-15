"""Object-level scoring for a completed active inspection episode."""

from math import isfinite
from statistics import median


def active_readout(views, suspect_pose=None):
    """Return local-verification and naive maximum scores for calibrated views.

    Verification replaces the suspect coverage score with the median of that
    score and the valid refinement scores, then takes the coverage maximum.
    Missing or non-finite scores are ignored. With no calibrated coverage,
    the verified score is None.
    """
    coverage, refinement = [], []
    for view in views:
        value = view.get("z")
        if value is None or not isfinite(value):
            continue
        if view.get("refine"):
            refinement.append(float(value))
        else:
            coverage.append((view["pose"], float(value)))
    if not coverage:
        return None, max(refinement, default=None)
    scores = [value for _, value in coverage]
    naive = max(scores + refinement)
    if refinement:
        suspect = next((i for i, (pose, _) in enumerate(coverage) if pose == suspect_pose),
                       max(range(len(scores)), key=scores.__getitem__))
        scores[suspect] = median([scores[suspect], *refinement])
    return max(scores), naive
