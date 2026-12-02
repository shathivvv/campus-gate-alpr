"""Groups a vehicle's movements into visits for the vehicle history page."""


def pair_visits(movements):
    """Movements (oldest first, each with a "direction" of IN or OUT) -> visits.

    Each visit is {"in": entry, "out": exit}. An entry with no later exit (still inside,
    or the exit wasn't seen) has out=None; an exit with no entry before it has in=None.
    """
    visits, open_visit = [], None
    for movement in movements:
        if movement["direction"] == "IN":
            if open_visit:
                visits.append(open_visit)  # previous exit was missed
            open_visit = {"in": movement, "out": None}
        elif open_visit:
            open_visit["out"] = movement
            visits.append(open_visit)
            open_visit = None
        else:
            visits.append({"in": None, "out": movement})  # entry was missed
    if open_visit:
        visits.append(open_visit)
    return visits
