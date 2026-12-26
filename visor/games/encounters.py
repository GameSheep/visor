"""Estimate extra encounters from visible bearings and range estimates in a local plane."""

from math import cos, hypot, radians, sin


def crossing_risks(contacts, endpoint, radius, *, exclude=None):
    """Count contacts whose clearance along a move falls inside the adapter's safety radius.

    The origin is the player. A move away from a nearby contact is allowed.
    Contacts without a range cannot provide a geometric clearance.
    """
    dx, dy = endpoint
    length_sq = dx * dx + dy * dy
    risks = []
    for mob in contacts:
        if mob.id == exclude or mob.yards is None:
            continue
        angle = radians(mob.bearing)
        x, y = mob.yards * sin(angle), mob.yards * cos(angle)
        projection = x * dx + y * dy
        if projection <= 0 or length_sq == 0:
            continue
        t = min(1., projection / length_sq)
        clearance = hypot(x - t * dx, y - t * dy)
        if clearance < radius:
            risks.append((mob.id, clearance))
    return risks


def approach_risks(target, contacts, radius):
    if target.yards is None:
        return []
    angle = radians(target.bearing)
    return crossing_risks(contacts, (target.yards * sin(angle), target.yards * cos(angle)),
                          radius, exclude=target.id)
