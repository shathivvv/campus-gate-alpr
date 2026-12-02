"""Works out whether a vehicle is driving in or out of the gate from its plate size.

The camera faces the road. A car driving towards it (entering) shows its front plate,
and the plate gets bigger in every frame. A car driving away (leaving) shows its rear
plate, which gets smaller. Comparing the plate width at the start and end of the
confirming reads therefore gives the direction.
"""
from statistics import median


def travel_direction(widths, min_change=0.08, in_when_approaching=True):
    """Plate widths in time order -> "IN", "OUT", or None if the size barely changed.

    The start and end sizes are medians of the first and last half of the reads,
    so one badly sized detection box can't flip the result.
    """
    if len(widths) < 2:
        return None
    half = max(1, len(widths) // 2)
    first, last = median(widths[:half]), median(widths[-half:])
    if first <= 0:
        return None
    change = (last - first) / first
    if abs(change) < min_change:
        return None
    approaching = change > 0
    return "IN" if approaching == in_when_approaching else "OUT"


def fallback_direction(last_direction, minutes_since=None, min_stay=5):
    """When the size can't tell: a car that has been inside a while must be leaving, otherwise it's arriving.

    A car that entered only minutes ago and is seen again is far more likely to be coming in
    again (e.g. it turned around at the gate) than leaving, so it needs min_stay minutes inside.
    """
    stayed = minutes_since is None or minutes_since >= min_stay
    return "OUT" if last_direction == "IN" and stayed else "IN"


class PlateTrack:
    """Follows the plate box from frame to frame while one vehicle passes the camera.

    Call update() for every processed frame with the plate box (x1, y1, x2, y2), or None
    when no plate was detected. When the vehicle has left the view (no plate for max_gap
    seconds), a different vehicle's plate appears (the box jumps), or the track has lasted
    max_duration seconds (a vehicle standing in view), update() returns the
    finished track as (start_time, end_time, widths); otherwise None.
    """

    def __init__(self, max_gap=0.6, max_jump=2.0, max_duration=12.0):
        self.max_gap = max_gap
        self.max_jump = max_jump  # centre moving more than this many plate-widths = another vehicle
        self.max_duration = max_duration  # a vehicle standing in view still gets a result
        self.start = self.last_time = None
        self.widths, self.last_box = [], None

    def finish(self):
        """Ends the current track (e.g. when the video ends) and returns it, or None."""
        done = (self.start, self.last_time, self.widths) if self.widths else None
        self.start = self.last_time = None
        self.widths, self.last_box = [], None
        return done

    def update(self, now, box):
        if box is None:
            if self.widths and now - self.last_time > self.max_gap:
                return self.finish()
            return None

        finished = None
        if self.widths:
            px1, _, px2, _ = self.last_box
            last_width, last_centre = px2 - px1, (px1 + px2) / 2
            jumped = abs((box[0] + box[2]) / 2 - last_centre) > self.max_jump * last_width
            too_long = now - self.start > self.max_duration
            if now - self.last_time > self.max_gap or jumped or too_long:
                finished = self.finish()
        if not self.widths:
            self.start = now
        self.widths.append(box[2] - box[0])
        self.last_time, self.last_box = now, box
        return finished
