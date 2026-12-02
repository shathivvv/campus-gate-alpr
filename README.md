# UMPSA Campus Gate ALPR

[![tests](https://github.com/shathivvv/campus-gate-alpr/actions/workflows/tests.yml/badge.svg)](https://github.com/shathivvv/campus-gate-alpr/actions/workflows/tests.yml)

Automatic license plate recognition for a campus gate. It finds Malaysian plates in a live
camera or recorded video, reads them, checks them against a registry of staff and student
vehicles, and logs each entry to a live web dashboard.

Final-year project, Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA).

## How it works

```
video / webcam ──► YOLO plate detector ──► plate crop ──► PaddleOCR ──► format check ──► vote across frames ──► MySQL log
     (thread)          (custom-trained)                    (separate process)            (3 matching reads)        │
                                                                                                                    ▼
                                                        Flask dashboard ◄── MJPEG stream + /api/data ◄──────────────┘
```

- **Detection:** a YOLO model trained on Malaysian plates (`models/plate_yolo.pt`) runs on every frame.
- **OCR in its own process:** OCR is the slow step, so it runs in a separate process. That keeps it
  off the video thread, and Python's GIL can't make the two compete. Frames are only sent while the
  OCR worker is free, so a backlog can never build up.
- **Plate format check:** OCR text is cleaned and matched against the Malaysian plate format
  (e.g. `WA1234B`). Two-line plates are joined before matching.
- **Voting:** one OCR read can be wrong (blur, glare, `0` vs `O`). A plate is logged only after
  3 matching reads within 4 seconds, and the same plate isn't logged again for 15 seconds.
- **Real-time video playback:** recorded footage plays at its real speed. When detection falls
  behind, frames are skipped, just as a live gate camera would drop them.

## Dashboard

The dashboard is built for the admin who watches vehicles come in and out (*keluar masuk*).
Every page has an English / Bahasa Melayu toggle.

**Live Monitor** (`/`)
- Banner for each vehicle: *"Welcome, (name) / ABC1234 to Fakulti Komputeran"* (green) or
  *"Welcome Visitor"* (amber) when entering, *"Goodbye, (name)"* / *"Thank you for visiting"* when
  leaving, and a red banner with a beep for watchlist vehicles.
- Today at a glance: inside now, entries, exits, registered, visitors, unique vehicles.
- Live video, latest movements with IN/OUT and a photo, **who is currently inside** and for how
  long, alerts (watchlist hits, visitors still inside after hours), entries and exits per hour.

**Records** (`/records`)
- Search by plate or owner; filter by direction, status, date range and alerts; photo of every
  movement; export to CSV.

**Vehicles** (`/vehicles`)
- Register, edit and remove vehicles and owners, including **guest passes with an expiry date**
  (an expired pass is treated as a visitor).
- **Watchlist**: plates that raise an alert when they pass the gate.

**Vehicle history** (`/vehicle/<plate>`, click any plate)
- Owner, whether it is inside now, number of visits, first/last seen, usual arrival time,
  average stay, and every visit with entry and exit times and photos.

### Entry and exit detection
A car driving towards the camera shows its front plate, which grows in every frame; a car
driving away shows its rear plate, which shrinks. The camera thread follows the plate box while
a vehicle passes (`direction.PlateTrack`) and, once it has left the view, the plate-size change
decides IN or OUT (8% or more). When the change is too small to tell, the vehicle's state
decides: a vehicle that has been inside for at least 5 minutes is leaving, otherwise entering.
On the video1 footage the size trend alone got 33 of 39 entering cars and both leaving cars
right, with 4 unclear (the state rule then gives IN) and 2 wrong.

Movements are logged once the vehicle has passed, so the banner appears about a second after
the car goes by. Snapshots are saved to `snapshots/` (kept out of git: they show real plates).

Settings in `config.py`: `ALPR_FACULTY_NAME`, `ALPR_WELCOME_SECONDS`, `ALPR_IN_WHEN_APPROACHING`
(set to 0 if the camera faces outgoing traffic), `ALPR_DIRECTION_MIN_CHANGE`,
`ALPR_MIN_STAY_MINUTES`, `ALPR_AFTER_HOURS_START` / `END`.

An existing database is upgraded automatically when `app.py` starts (new columns
`direction`, `alert`, `valid_until` and a `WATCHLIST` table); nothing is deleted.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create the database (MySQL, e.g. via XAMPP):

```bash
mysql -u root < schema.sql
```

## Running

```bash
# Dashboard on recorded footage (put videos in videos/, which git ignores)
python app.py --source videos/gate_entry.mp4 --loop

# Several videos played one after another (folders and * patterns work too);
# the dashboard has a "Next video" button to skip ahead
python app.py --source videos/clip1.mp4 "videos/VID_*.mp4" --loop

# Dashboard on the laptop webcam
python app.py

# Single-image demo (Gradio)
python main.py
```

Then open http://127.0.0.1:5000.

Settings such as the detection threshold, vote count and database login can be overridden
with environment variables. They are all listed in [`config.py`](config.py).

## Tests

```bash
python -m pytest tests
```

## Results

**Accuracy:** 13.5 minutes of 4K daytime footage recorded at the Faculty of Computing,
44 vehicles approaching the camera, each checked against the plate read by eye.

| Measure | v1 | v2 (current) |
|---|---|---|
| Plate detected on the vehicle | 44 / 44 (100%) | 44 / 44 (100%) |
| Exact plate logged correctly | 37 / 44 (84%) | **39 / 44 (89%)** |
| Wrong plates logged | 4 | **1** |

What changed in v2, and why:
- **Two-line plates** (0/2 -> 2/2): PaddleOCR's text detector found only one of the two lines,
  so near-square plate crops are now read as separate top and bottom halves.
- **Partial-read duplicates** (3 -> 0): after logging `WA1234B` the system also logged `A1234B`.
  A plate that is contained in, or one character away from, a plate logged in the last 15 s
  is now treated as the same car.
- **Tried and rejected:** confirming a plate after 2 matching reads instead of 3. It rescued
  one more vehicle but logged 4 more wrong plates, so it stays at 3.

Remaining misses: a narrow `1` dropped (one wrong plate), `Q` read as `O`, a car that passed
too quickly for 3 reads, and a bus whose plate is small and mounted high.

**Speed:**

| Step | Speed (laptop CPU) |
|---|---|
| OCR per plate, PaddleOCR default models | ~3.4 s |
| OCR per plate, mobile models (used) | ~0.12 s |
| Dashboard on 1080p video | ~6 frames/s shown, real-time playback |

To re-run the evaluation:

```bash
# 1. Detect plates once (slow on long 4K video); saves every plate crop
python scan_video.py videos/gate_entry.mp4 --sample-fps 10

# 2. OCR + voting + scoring against an answer key (a few minutes; re-run after any change)
python evaluate.py runs/scan_gate_entry --truth eval/ground_truth_gate_entry.csv
```

The answer key is a CSV with `time_s` and `true_plate` per vehicle. It holds real people's
plate numbers, so `eval/` is kept out of git.

## Known limitations / next steps

- Only the most confident plate in a frame is read, which fits a single-lane gate.
- Votes are grouped by text, not by vehicle. Object tracking (e.g. ByteTrack) would tie reads to one car.
- Only tested on daytime footage; night, rain and steep angles are untested.
