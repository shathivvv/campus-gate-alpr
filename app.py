"""Campus gate ALPR: detects plates on a webcam or recorded video and streams to a web dashboard.

    python app.py                                   # laptop webcam
    python app.py --source videos/gate.mp4 --loop   # recorded footage, restarts when it ends
    python app.py --source videos/ --loop           # every video in the folder, one after another
    python app.py --source none                     # start empty; upload videos from the dashboard
"""
import argparse
import csv
import datetime
import io
import multiprocessing as mp
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from ultralytics import YOLO

import config
from db_handler import DatabaseHandler
from direction import PlateTrack
from plate_reader import crop_plate, normalize
from sources import VIDEO_EXTENSIONS, expand_sources
from visits import pair_visits

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024**3  # largest video upload: 4 GB

# Latest annotated frame, shared by the capture thread and the video stream.
output_frame = None
frame_id = 0
frame_lock = threading.Lock()
source_label = "Live Camera Feed"

# Playlist shared by the capture thread and the upload route: webcam index (int) or video paths.
playlist = []
playlist_lock = threading.Lock()
jump_to = None  # playlist index to play next (set when a video is uploaded)
skip_video = threading.Event()  # set by "Next video" and by uploads to end the current video
UPLOAD_DIR = Path(__file__).resolve().parent / "videos" / "uploads"

# --- BACKGROUND PROCESS: PaddleOCR, voting & database ---
def save_snapshot(plate, jpeg_bytes):
    """Saves the photo of a confirmed movement; returns its path relative to SNAPSHOT_DIR."""
    now = datetime.datetime.now()
    relative = f"{now:%Y-%m-%d}/{now:%H%M%S}_{plate}.jpg"
    path = config.SNAPSHOT_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg_bytes)
    return relative

def ocr_db_worker(input_queue, worker_busy, worker_ready):
    from queue import Empty

    from direction import fallback_direction, travel_direction
    from plate_reader import create_ocr, read_plate
    from voter import PlateVoter

    print("[Worker] Loading PaddleOCR and Database...")
    ocr = create_ocr()
    db = DatabaseHandler()
    voter = PlateVoter(config.MIN_VOTES, config.VOTE_WINDOW, config.LOG_COOLDOWN)

    def log_movement(c, trend):
        # Size trend when it is clear; otherwise the vehicle's state (already inside -> leaving).
        direction = trend or fallback_direction(*db.last_movement(c["plate"]), config.MIN_STAY_MINUTES)
        status = "Registered" if db.authorize_vehicle(c["plate"]) else "Visitor"
        alert = db.watchlist_reason(c["plate"])
        image_ref = save_snapshot(c["plate"], c["snapshot"])
        db.log_entry(c["plate"], status, c["confidence"], image_ref, direction, alert)
        print(f"\n[Worker] Logged {c['plate']} {direction} as {status} (OCR confidence {c['confidence']:.2f}"
              f"{', size trend' if trend else ', no clear size trend'})" + (f" WATCHLIST: {alert}" if alert else "") + "\n")

    # Confirmed plates waiting for their vehicle to leave the view, when the direction becomes clear.
    pending = []

    print("[Worker] Ready and waiting for plates...")
    worker_ready.set()
    while True:
        try:
            item = input_queue.get(timeout=1.0)
        except Empty:
            item = {}  # nothing new; still check for confirmations that waited too long
        if item is None:
            break
        try:
            if "track" in item:
                # The vehicle has left the view: its plate-size trend over the whole pass gives the direction.
                start, end, widths = item["track"]
                trend = travel_direction(widths, config.DIRECTION_MIN_CHANGE, config.IN_WHEN_APPROACHING)
                for c in [p for p in pending if start - 0.5 <= p["time"] <= end + 2.0]:  # OCR can lag the camera
                    pending.remove(c)
                    log_movement(c, trend)

            elif "crop" in item:
                reading = read_plate(ocr, item["crop"])
                if reading is not None:
                    text, score = reading
                    print(f"[Worker] Read {text} ({score:.2f})")
                    # Each read carries its plate width and a snapshot of the vehicle.
                    confirmed = voter.add(text, score, time.time(), info=(item["width"], item["snapshot"]))
                    if confirmed:
                        plate, confidence = confirmed
                        # The largest plate is the closest, clearest view of the vehicle.
                        _, snapshot = max(voter.confirmed_info, key=lambda info: info[0])
                        pending.append({"time": time.time(), "plate": plate, "confidence": confidence,
                                        "snapshot": snapshot})

            # Safety net: log a confirmation whose vehicle never left the view (or whose track was missed).
            for c in [p for p in pending if time.time() - p["time"] > config.PENDING_TIMEOUT]:
                pending.remove(c)
                log_movement(c, None)
        except Exception as e:
            print(f"[Worker Error] {e}")
        finally:
            if "crop" in item:
                worker_busy.value = False

# --- CAMERA THREAD: YOLO & Video Capture ---
def open_source(source):
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap if cap.isOpened() else None

def show_message(text):
    """Puts a plain message frame on the video stream (e.g. while waiting for an upload)."""
    global output_frame, frame_id
    frame = np.full((540, 960, 3), (40, 32, 24), dtype=np.uint8)
    cv2.putText(frame, text, (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    with frame_lock:
        output_frame = frame
        frame_id += 1

def snapshot_jpeg(frame, box):
    """A smaller copy of the frame with the plate boxed, as JPEG bytes (cheap to send to the worker)."""
    scale = config.SNAPSHOT_WIDTH / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = (int(v * scale) for v in box)
    cv2.rectangle(small, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

def detect_and_queue(yolo_model, frame, input_queue, worker_busy):
    """Draws every detected plate and sends the most confident one to OCR if the worker is free.
    Returns the most confident plate box, or None."""
    boxes = yolo_model.predict(frame, conf=config.DET_CONF, imgsz=config.DET_IMGSZ, verbose=False)[0].boxes
    if len(boxes) == 0:
        return None
    box = boxes.xyxy[int(boxes.conf.argmax())].tolist()

    # Crop before drawing, otherwise the green rectangle ends up inside the OCR image.
    item = None
    if not worker_busy.value:
        plate_crop = crop_plate(frame, box)
        if plate_crop is not None:
            item = {"crop": plate_crop, "width": box[2] - box[0], "snapshot": snapshot_jpeg(frame, box)}

    for (x1, y1, x2, y2), conf in zip(boxes.xyxy.int().tolist(), boxes.conf.tolist()):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, f"Plate {conf:.2f}", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if item is not None:
        worker_busy.value = True
        input_queue.put(item)
    return box

def camera_yolo_worker(loop, input_queue, worker_busy, worker_ready):
    """Plays each playlist entry in turn: the webcam, or videos (including uploaded ones)."""
    global source_label, jump_to
    print("Loading YOLO on Main Process...")
    yolo_model = YOLO(config.MODEL_PATH)

    # OCR takes a while to load; starting the video earlier would miss the first cars.
    show_message("Loading models...")
    print("[Camera] Waiting for OCR worker before playing...")
    worker_ready.wait()

    index = 0
    while True:
        with playlist_lock:
            if jump_to is not None:
                index, jump_to = jump_to, None
            elif index >= len(playlist) and loop and playlist:
                index = 0
            source = playlist[index] if index < len(playlist) else None
            total = len(playlist)

        if source is None:
            source_label = "Waiting for a video"
            show_message("Upload a video to start" if total == 0 else "Finished. Upload another video.")
            skip_video.wait(timeout=0.5)  # an upload sets this
            skip_video.clear()
            continue

        cap = open_source(source)
        if cap is None:
            print(f"[Camera] Could not open {source}")
            index += 1
            continue
        if isinstance(source, int):
            source_label = "Live Camera Feed"
        else:
            source_label = f"Recorded Video {index + 1} of {total}: {Path(source).name}"
        print(f"[Camera] Playing {source_label}")
        play(yolo_model, cap, not isinstance(source, int), input_queue, worker_busy)
        cap.release()
        index += 1

def play(yolo_model, cap, is_file, input_queue, worker_busy):
    """Shows one video (or the webcam) until it ends or the dashboard asks for the next video."""
    global output_frame, frame_id
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0  # 0 when the file doesn't say
    start, frame_no = time.perf_counter(), 0
    skip_video.clear()
    track = PlateTrack()  # follows the plate across frames to tell entering from leaving

    while not skip_video.is_set():
        ret, frame = cap.read()
        if not ret:
            if is_file:
                break
            time.sleep(0.05)  # webcam hiccup: retry without spinning the CPU
            continue
        frame_no += 1

        finished = track.update(time.time(), detect_and_queue(yolo_model, frame, input_queue, worker_busy))
        if finished:
            input_queue.put({"track": finished})

        with frame_lock:
            output_frame = frame
            frame_id += 1

        if is_file:
            # Play the video at its real speed, like a live gate camera. If detection is
            # slower than the video, skip frames to catch up; if faster, wait.
            lag = time.perf_counter() - (start + frame_no / fps)
            if lag < 0:
                time.sleep(-lag)
            else:
                for _ in range(int(lag * fps)):
                    if not cap.grab():
                        break
                    frame_no += 1

    finished = track.finish()
    if finished:
        input_queue.put({"track": finished})

# --- FLASK STREAMING LOGIC ---
def generate_video_stream():
    last_sent = -1
    while True:
        with frame_lock:
            frame, current_id = output_frame, frame_id
        # Frames are never modified after being published, so encoding outside the lock is safe.
        if frame is None or current_id == last_sent:
            time.sleep(0.01)
            continue
        last_sent = current_id

        ok, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# --- FLASK ROUTES ---
@app.route('/')
def index():
    return render_template('index.html', source_label=source_label, faculty=config.FACULTY_NAME)

@app.route('/video_feed')
def video_feed():
    return Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

def entry_json(row):
    """One entry-log row in the shape the dashboard uses."""
    return {
        "plate": row["plate_number"],
        "status": row["auth_result"],
        "direction": row.get("direction") or "IN",
        "name": row["full_name"],
        "category": row["category"],
        "confidence": round(row["confidence"] or 0, 2),
        "date": row["time_stamp"].strftime("%Y-%m-%d"),
        "time": row["time_stamp"].strftime("%H:%M:%S"),
        "photo": f"/snapshots/{row['image_ref']}" if row.get("image_ref") else None,
        "alert": row.get("alert"),
    }

def is_after_hours(now=None):
    hour = (now or datetime.datetime.now()).hour
    return hour >= config.AFTER_HOURS_START or hour < config.AFTER_HOURS_END

def inside_json(row):
    entry = entry_json(row)
    entry["minutes_inside"] = max(0, (row["seconds_ago"] or 0) // 60)
    entry["after_hours"] = is_after_hours() and row["auth_result"] == "Visitor"
    return entry

@app.route('/snapshots/<path:name>')
def snapshot(name):
    # send_from_directory refuses paths that try to leave SNAPSHOT_DIR
    return send_from_directory(config.SNAPSHOT_DIR, name)

@app.route('/api/data')
def get_data():
    """Everything the live monitor shows: banner, latest movements, who is inside, today's numbers, alerts."""
    today = datetime.date.today()
    try:
        db = DatabaseHandler()
        logs = db.recent_entries(10)
        inside = [inside_json(r) for r in db.inside_now()]
        summary = db.day_summary(today)
        hourly = db.hourly_counts(today)
        alerts = db.recent_alerts()
    except Exception as e:
        return jsonify({"error": f"Database unavailable: {e}"}), 503

    # Show the banner for the latest vehicle for a few seconds after it is logged.
    welcome = None
    if logs and logs[0]["seconds_ago"] is not None and logs[0]["seconds_ago"] < config.WELCOME_SECONDS:
        welcome = entry_json(logs[0])

    summary["inside"] = len(inside)
    return jsonify({
        "source_label": source_label,
        "faculty": config.FACULTY_NAME,
        "welcome": welcome,
        "logs": [entry_json(r) for r in logs],
        "inside": inside,
        "after_hours_visitors": [r for r in inside if r["after_hours"]],
        "alerts": [entry_json(r) for r in alerts],
        "summary": summary,
        "hourly": hourly,
    })

def records_filters():
    """Reads the search filters shared by the records table and its CSV export."""
    def day(name):
        value = request.args.get(name) or None
        return datetime.date.fromisoformat(value) if value else None
    return {
        "text": request.args.get("q", "").strip(),
        "status": request.args.get("status", ""),
        "direction": request.args.get("direction", ""),
        "date_from": day("from"),
        "date_to": day("to"),
        "alerts_only": request.args.get("alerts") == "1",
    }

@app.route('/records')
def records():
    return render_template('records.html')

@app.route('/api/records')
def get_records():
    try:
        rows = DatabaseHandler().search_entries(**records_filters())
    except ValueError:
        return jsonify({"error": "Invalid date"}), 400
    return jsonify({"entries": [entry_json(r) for r in rows]})

@app.route('/records/export.csv')
def export_records():
    rows = DatabaseHandler().search_entries(**records_filters(), limit=100000)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Date", "Time", "Direction", "Plate", "Owner", "Category", "Status",
                     "OCR confidence", "Watchlist alert", "Photo"])
    for r in map(entry_json, rows):
        writer.writerow([r["date"], r["time"], r["direction"], r["plate"], r["name"] or "", r["category"] or "",
                         r["status"], r["confidence"], r["alert"] or "", r["photo"] or ""])
    filename = f"alpr_entries_{datetime.date.today()}.csv"
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={filename}"})

# --- vehicle registry and watchlist ---
CATEGORIES = {"Student", "Staff", "Guest"}

def clean_plate(value):
    plate = normalize(value or "")
    if not 2 <= len(plate) <= 15:
        raise ValueError("Enter a valid plate number")
    return plate

def vehicle_json(row):
    return {
        "plate": row["plate_number"], "name": row["full_name"], "category": row["category"],
        "matric_no": row["matric_no"], "staff_no": row["staff_no"], "faculty": row["faculty"],
        "contact": row["contact"], "make": row["vehicle_make"], "colour": row["vehicle_colour"],
        "valid_until": row["valid_until"].isoformat() if row["valid_until"] else None,
        "expired": bool(row["expired"]),
    }

@app.route('/vehicles')
def vehicles_page():
    return render_template('vehicles.html')

@app.route('/api/vehicles')
def list_vehicles():
    rows = DatabaseHandler().list_vehicles(request.args.get("q", "").strip())
    return jsonify({"vehicles": [vehicle_json(r) for r in rows]})

@app.route('/api/vehicles', methods=['POST'])
def save_vehicle():
    """Adds a vehicle, or updates one when "original_plate" is given."""
    body = request.get_json(silent=True) or {}
    try:
        plate = clean_plate(body.get("plate"))
        name = (body.get("name") or "").strip()
        if not name:
            raise ValueError("Enter the owner's name")
        category = body.get("category")
        if category not in CATEGORIES:
            raise ValueError("Choose Student, Staff or Guest")
        valid_until = body.get("valid_until") or None
        if valid_until:
            datetime.date.fromisoformat(valid_until)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    db = DatabaseHandler()
    original = body.get("original_plate") or None
    if plate != original and db.get_vehicle(plate):
        return jsonify({"error": f"{plate} is already registered"}), 400

    def text(key):
        return (body.get(key) or "").strip() or None

    db.save_vehicle({
        "plate_number": plate, "full_name": name, "category": category, "valid_until": valid_until,
        "matric_no": text("matric_no"), "staff_no": text("staff_no"), "faculty": text("faculty"),
        "contact": text("contact"), "vehicle_make": text("make"), "vehicle_colour": text("colour"),
    }, original_plate=original)
    return jsonify({"ok": True, "plate": plate})

@app.route('/api/vehicles/<plate>', methods=['DELETE'])
def delete_vehicle(plate):
    if not DatabaseHandler().delete_vehicle(plate):
        return jsonify({"error": "Vehicle not found"}), 404
    return jsonify({"ok": True})

@app.route('/api/watchlist')
def list_watchlist():
    rows = DatabaseHandler().list_watchlist()
    return jsonify({"watchlist": [{"plate": r["plate_number"], "reason": r["reason"],
                                   "added": r["added_at"].strftime("%Y-%m-%d %H:%M")} for r in rows]})

@app.route('/api/watchlist', methods=['POST'])
def add_watchlist():
    body = request.get_json(silent=True) or {}
    try:
        plate = clean_plate(body.get("plate"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    reason = (body.get("reason") or "").strip()
    if not reason:
        return jsonify({"error": "Enter a reason"}), 400
    DatabaseHandler().add_watchlist(plate, reason[:255])
    return jsonify({"ok": True, "plate": plate})

@app.route('/api/watchlist/<plate>', methods=['DELETE'])
def remove_watchlist(plate):
    DatabaseHandler().remove_watchlist(plate)
    return jsonify({"ok": True})

# --- vehicle history ---
@app.route('/vehicle/<plate>')
def vehicle_page(plate):
    return render_template('vehicle.html', plate=normalize(plate))

@app.route('/api/vehicle/<plate>')
def vehicle_history(plate):
    plate = normalize(plate)
    db = DatabaseHandler()
    movements = db.vehicle_movements(plate)
    vehicle = db.get_vehicle(plate)

    visits, stays = [], []
    for v in reversed(pair_visits(movements)):  # newest first
        minutes = None
        if v["in"] and v["out"]:
            minutes = int((v["out"]["time_stamp"] - v["in"]["time_stamp"]).total_seconds() // 60)
            stays.append(minutes)
        visits.append({"in": entry_json(v["in"]) if v["in"] else None,
                       "out": entry_json(v["out"]) if v["out"] else None,
                       "minutes": minutes})

    hours = [m["time_stamp"].hour for m in movements if m["direction"] == "IN"]
    return jsonify({
        "plate": plate,
        "vehicle": vehicle_json(vehicle) if vehicle else None,
        "watchlist": db.watchlist_reason(plate),
        "inside": plate in {r["plate_number"] for r in db.inside_now()},
        "stats": {
            "visits": len(hours),
            "first_seen": movements[0]["time_stamp"].strftime("%Y-%m-%d %H:%M") if movements else None,
            "last_seen": movements[-1]["time_stamp"].strftime("%Y-%m-%d %H:%M") if movements else None,
            "usual_hour": max(set(hours), key=hours.count) if hours else None,
            "average_minutes": round(sum(stays) / len(stays)) if stays else None,
        },
        "visits": visits,
    })

@app.route('/api/next', methods=['POST'])
def next_video():
    skip_video.set()
    return jsonify({"ok": True})

@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify({"error": "File is too large (max 4 GB)"}), 413

@app.errorhandler(Exception)
def server_error(error):
    # Return JSON so the dashboard can show the reason instead of a generic failure.
    print(f"[Server Error] {error}")
    code = getattr(error, "code", 500)
    return jsonify({"error": str(error)}), code if isinstance(code, int) else 500

@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Saves an uploaded video into videos/uploads/ and plays it straight away."""
    global jump_to
    file = request.files.get("video")
    if file is None or not file.filename:
        return jsonify({"error": "No file selected"}), 400
    if Path(file.filename).suffix.lower() not in VIDEO_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type. Use {', '.join(sorted(VIDEO_EXTENSIONS))}"}), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    # secure_filename strips path tricks like "../" from the uploaded name.
    path = UPLOAD_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{secure_filename(file.filename)}"
    file.save(path)

    cap = cv2.VideoCapture(str(path))
    readable = cap.isOpened() and cap.read()[0]
    cap.release()
    if not readable:
        path.unlink(missing_ok=True)
        return jsonify({"error": "That file couldn't be read as a video"}), 400

    with playlist_lock:
        playlist.append(str(path))
        jump_to = len(playlist) - 1
    skip_video.set()
    print(f"[Upload] Saved {path.name}, playing it now")
    return jsonify({"ok": True, "name": path.name})

# --- MAIN EXECUTION ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Campus gate ALPR dashboard")
    parser.add_argument("--source", nargs="+", default=["0"],
                        help="webcam index (e.g. 0), one or more video files / folders / patterns played in order, "
                             "or 'none' to start empty and upload from the dashboard")
    parser.add_argument("--loop", action="store_true", help="replay the video(s) when they end")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open the dashboard from other devices")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    sources = [] if args.source == ["none"] else expand_sources(args.source)
    if args.source != ["none"] and not sources:
        parser.error(f"no videos found for: {' '.join(args.source)}")
    missing = [p for p in sources if isinstance(p, str) and not Path(p).is_file()]
    if missing:
        parser.error(f"video file not found: {', '.join(missing)}")
    playlist.extend(sources)

    try:
        DatabaseHandler().ensure_schema()  # adds the entry/exit, guest pass and watchlist columns if missing
    except Exception as e:
        print(f"[SYSTEM] Database not ready ({e}). Start MySQL in XAMPP; entries won't be saved until then.")

    mp.set_start_method('spawn', force=True)

    ocr_queue = mp.Queue(maxsize=8)  # at most one plate crop at a time, plus small track messages
    worker_busy = mp.Value('b', False)
    worker_ready = mp.Event()

    worker = mp.Process(target=ocr_db_worker, args=(ocr_queue, worker_busy, worker_ready), daemon=True)
    worker.start()

    threading.Thread(target=camera_yolo_worker, args=(args.loop, ocr_queue, worker_busy, worker_ready), daemon=True).start()

    print(f"\n[SYSTEM] Starting Web Server... Open http://127.0.0.1:{args.port} in your browser.\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
