"""Directional clearance rules in centimetres, independent of GPIO."""

import math


def guard_limits(clearance):
    # Provisional braking allowance. Tune from measured stopping distances.
    brake = max(20.0, float(clearance) + 10.0)
    return brake, brake + 5.0


def obstacle_blocks(
    a, b, front, rear, previous, brake, start, enabled, latched, manual
):
    blocked = []
    for side, sign, distance in (("front", 1, front), ("rear", -1, rear)):
        if not any(v * sign > 0 for v in (a, b)):
            latched.discard(side)
            continue
        moving = any(v * sign > 0 for v in previous)
        limit = brake if moving else start
        if enabled and (
            side in latched
            or distance is None
            or not math.isfinite(distance)
            or distance <= limit
        ):
            blocked.append(side)
            if manual:
                latched.add(side)
    return blocked
