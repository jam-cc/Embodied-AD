"""Shared acquisition cost assumptions for RoboIAD-40."""

T_CAPTURE = 0.1
T_INFER = 0.3
ANG_SPEED = 2.0


def modeled_inspection_time(acquired_views, travel_radians, fallback_s=0.0):
    """Count successful captures, arm travel, and amortized calibration fallback."""
    return acquired_views * (T_CAPTURE + T_INFER) + travel_radians / ANG_SPEED + fallback_s
