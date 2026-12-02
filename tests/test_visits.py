from visits import pair_visits


def m(direction, t):
    return {"direction": direction, "t": t}


def test_entry_and_exit_make_one_visit():
    visits = pair_visits([m("IN", 1), m("OUT", 2)])
    assert [(v["in"]["t"], v["out"]["t"]) for v in visits] == [(1, 2)]


def test_still_inside_has_no_exit():
    visits = pair_visits([m("IN", 1), m("OUT", 2), m("IN", 3)])
    assert visits[-1]["in"]["t"] == 3 and visits[-1]["out"] is None


def test_missed_exit_and_missed_entry():
    visits = pair_visits([m("IN", 1), m("IN", 2), m("OUT", 3), m("OUT", 4)])
    assert [(v["in"] and v["in"]["t"], v["out"] and v["out"]["t"]) for v in visits] == [(1, None), (2, 3), (None, 4)]


def test_no_movements():
    assert pair_visits([]) == []
