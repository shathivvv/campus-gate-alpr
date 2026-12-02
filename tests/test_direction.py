from direction import PlateTrack, fallback_direction, travel_direction


def test_growing_plate_is_entering():
    assert travel_direction([60, 75, 90]) == "IN"


def test_shrinking_plate_is_leaving():
    assert travel_direction([120, 100, 80]) == "OUT"


def test_small_change_is_unknown():
    assert travel_direction([100, 103, 101]) is None
    assert travel_direction([100]) is None


def test_one_bad_box_does_not_flip_the_result():
    # median of each half: a single odd width in the middle doesn't matter
    assert travel_direction([60, 65, 140, 80, 90, 95]) == "IN"


def test_camera_facing_the_other_way():
    assert travel_direction([60, 75, 90], in_when_approaching=False) == "OUT"


def test_fallback_uses_the_last_known_state():
    assert fallback_direction("IN", minutes_since=120) == "OUT"
    assert fallback_direction("OUT", minutes_since=120) == "IN"
    assert fallback_direction(None, None) == "IN"


def test_fallback_needs_a_minimum_stay_before_leaving():
    assert fallback_direction("IN", minutes_since=2, min_stay=5) == "IN"   # seen again minutes later
    assert fallback_direction("IN", minutes_since=5, min_stay=5) == "OUT"


def test_track_finishes_after_the_plate_disappears():
    track = PlateTrack(max_gap=0.6)
    assert track.update(0.0, (100, 0, 160, 20)) is None
    assert track.update(0.1, (100, 0, 170, 20)) is None
    assert track.update(0.2, None) is None          # brief miss: same vehicle
    assert track.update(0.3, (100, 0, 180, 20)) is None
    start, end, widths = track.update(1.0, None)    # gone for 0.7 s
    assert (start, end, widths) == (0.0, 0.3, [60, 70, 80])
    assert travel_direction(widths) == "IN"


def test_a_jump_to_another_place_starts_a_new_track():
    track = PlateTrack()
    track.update(0.0, (100, 0, 150, 20))
    finished = track.update(0.1, (900, 0, 950, 20))  # another vehicle far away in the frame
    assert finished == (0.0, 0.0, [50])
    assert track.widths == [50]


def test_a_vehicle_standing_in_view_still_finishes():
    track = PlateTrack(max_duration=12.0)
    for i in range(30):  # a frame every 0.5 s, plate never disappears
        finished = track.update(i * 0.5, (100, 0, 150, 20))
        if finished:
            break
    assert finished[0] == 0.0 and finished[1] == 12.0
