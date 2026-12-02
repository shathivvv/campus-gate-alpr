import mysql.connector

import config

# Entry log joined with the vehicle owner, so the dashboard can show who came in or out.
ENTRY_SELECT = """
    SELECT e.log_id, e.plate_number, e.auth_result, e.confidence, e.time_stamp,
           e.direction, e.image_ref, e.alert,
           o.full_name, o.category,
           TIMESTAMPDIFF(SECOND, e.time_stamp, NOW()) AS seconds_ago
    FROM ENTRY_LOG e
    LEFT JOIN REGISTERED_VEHICLE v ON v.plate_number = e.plate_number
    LEFT JOIN REGISTERED_OWNER o ON o.owner_id = v.owner_id
"""

# A vehicle counts as inside if its latest log in this many hours is an entry.
INSIDE_WINDOW_HOURS = 24

# Columns added after the FYP1 schema; ensure_schema() adds any that are missing.
UPGRADES = [
    ("ENTRY_LOG", "direction", "ALTER TABLE ENTRY_LOG ADD COLUMN direction VARCHAR(3) NOT NULL DEFAULT 'IN'"),
    ("ENTRY_LOG", "alert", "ALTER TABLE ENTRY_LOG ADD COLUMN alert VARCHAR(255) NULL"),
    ("REGISTERED_VEHICLE", "valid_until", "ALTER TABLE REGISTERED_VEHICLE ADD COLUMN valid_until DATE NULL"),
]


class DatabaseHandler:
    def __init__(self, db_config=None):
        self.db_config = db_config or config.DB_CONFIG

    def connect(self):
        return mysql.connector.connect(**self.db_config)

    def _query(self, sql, params=()):
        conn = self.connect()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows

    def _execute(self, statements):
        """Runs (sql, params) statements in one transaction."""
        conn = self.connect()
        cursor = conn.cursor()
        try:
            for sql, params in statements:
                cursor.execute(sql, params)
            conn.commit()
            return cursor.lastrowid
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
            conn.close()

    # --- schema ---

    def ensure_schema(self):
        """Upgrades an existing FYP1 database in place: adds the new columns and the WATCHLIST table."""
        existing = {(r["table"].upper(), r["col"].lower()) for r in self._query(
            "SELECT TABLE_NAME AS `table`, COLUMN_NAME AS col FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE()")}
        statements = [(sql, ()) for table, column, sql in UPGRADES if (table, column) not in existing]
        statements.append(("""
            CREATE TABLE IF NOT EXISTS WATCHLIST (
                plate_number VARCHAR(15) PRIMARY KEY,
                reason       VARCHAR(255) NOT NULL,
                added_at     DATETIME DEFAULT CURRENT_TIMESTAMP
            )""", ()))
        statements.append(("CREATE INDEX IF NOT EXISTS idx_entry_time ON ENTRY_LOG (time_stamp)", ()))
        statements.append(("CREATE INDEX IF NOT EXISTS idx_entry_plate ON ENTRY_LOG (plate_number)", ()))
        self._execute(statements)

    # --- gate pipeline ---

    def authorize_vehicle(self, plate_number):
        """Returns owner details if the plate is registered and its pass hasn't expired, else None."""
        rows = self._query("""
            SELECT v.plate_number, o.full_name, o.category, o.faculty, v.valid_until
            FROM REGISTERED_VEHICLE v
            JOIN REGISTERED_OWNER o ON v.owner_id = o.owner_id
            WHERE v.plate_number = %s AND (v.valid_until IS NULL OR v.valid_until >= CURDATE())
        """, (plate_number,))
        return rows[0] if rows else None

    def watchlist_reason(self, plate_number):
        rows = self._query("SELECT reason FROM WATCHLIST WHERE plate_number = %s", (plate_number,))
        return rows[0]["reason"] if rows else None

    def last_movement(self, plate_number):
        """(direction, minutes ago) of the plate's latest log within the inside window, or (None, None)."""
        rows = self._query(f"""
            SELECT direction, TIMESTAMPDIFF(MINUTE, time_stamp, NOW()) AS minutes_ago FROM ENTRY_LOG
            WHERE plate_number = %s AND time_stamp >= NOW() - INTERVAL {INSIDE_WINDOW_HOURS} HOUR
            ORDER BY log_id DESC LIMIT 1
        """, (plate_number,))
        return (rows[0]["direction"], rows[0]["minutes_ago"]) if rows else (None, None)

    def log_entry(self, plate_number, auth_result, confidence, image_ref=None, direction="IN", alert=None):
        """Logs one vehicle movement (IN or OUT) into ENTRY_LOG; returns its log_id."""
        return self._execute([("""
            INSERT INTO ENTRY_LOG (plate_number, auth_result, confidence, image_ref, direction, alert)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (plate_number, auth_result, float(confidence), image_ref, direction, alert))])

    # --- live monitor ---

    def recent_entries(self, limit=5):
        """Returns the latest movements with owner details, newest first."""
        return self._query(f"{ENTRY_SELECT} ORDER BY e.log_id DESC LIMIT %s", (limit,))

    def inside_now(self):
        """Vehicles whose latest movement in the inside window is an entry, longest inside first."""
        return self._query(f"""
            {ENTRY_SELECT}
            JOIN (SELECT plate_number, MAX(log_id) AS last_id FROM ENTRY_LOG
                  WHERE time_stamp >= NOW() - INTERVAL {INSIDE_WINDOW_HOURS} HOUR
                  GROUP BY plate_number) latest ON latest.last_id = e.log_id
            WHERE e.direction = 'IN'
            ORDER BY e.time_stamp
        """)

    def day_summary(self, day):
        """Counts for one day (a datetime.date)."""
        row = self._query("""
            SELECT SUM(direction = 'IN') AS entries,
                   SUM(direction = 'OUT') AS exits,
                   SUM(direction = 'IN' AND auth_result = 'Registered') AS registered,
                   SUM(direction = 'IN' AND auth_result = 'Visitor') AS visitors,
                   COUNT(DISTINCT plate_number) AS unique_vehicles,
                   SUM(alert IS NOT NULL) AS alerts
            FROM ENTRY_LOG WHERE DATE(time_stamp) = %s
        """, (day,))[0]
        return {key: int(value or 0) for key, value in row.items()}

    def hourly_counts(self, day):
        """Entries and exits per hour of the day (24 values each)."""
        rows = self._query("""
            SELECT HOUR(time_stamp) AS hour, direction, COUNT(*) AS n
            FROM ENTRY_LOG WHERE DATE(time_stamp) = %s
            GROUP BY hour, direction
        """, (day,))
        counts = {"IN": [0] * 24, "OUT": [0] * 24}
        for row in rows:
            if row["direction"] in counts:
                counts[row["direction"]][row["hour"]] = row["n"]
        return counts

    def recent_alerts(self, hours=24, limit=20):
        """Watchlist hits in the last few hours, newest first."""
        return self._query(f"""
            {ENTRY_SELECT}
            WHERE e.alert IS NOT NULL AND e.time_stamp >= NOW() - INTERVAL %s HOUR
            ORDER BY e.log_id DESC LIMIT %s
        """, (hours, limit))

    # --- records ---

    def search_entries(self, text="", status="", direction="", date_from=None, date_to=None,
                       alerts_only=False, limit=500):
        """Movements matching a plate/name search and filters; newest first."""
        conditions, params = [], []
        if text:
            conditions.append("(e.plate_number LIKE %s OR o.full_name LIKE %s)")
            params += [f"%{text}%", f"%{text}%"]
        if status:
            conditions.append("e.auth_result = %s")
            params.append(status)
        if direction:
            conditions.append("e.direction = %s")
            params.append(direction)
        if date_from:
            conditions.append("DATE(e.time_stamp) >= %s")
            params.append(date_from)
        if date_to:
            conditions.append("DATE(e.time_stamp) <= %s")
            params.append(date_to)
        if alerts_only:
            conditions.append("e.alert IS NOT NULL")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        return self._query(f"{ENTRY_SELECT} {where} ORDER BY e.log_id DESC LIMIT %s", (*params, limit))

    def vehicle_movements(self, plate_number):
        """Every movement of one plate, oldest first."""
        return self._query(f"{ENTRY_SELECT} WHERE e.plate_number = %s ORDER BY e.log_id", (plate_number,))

    # --- vehicle registry ---

    def list_vehicles(self, text=""):
        like = f"%{text}%"
        return self._query("""
            SELECT v.plate_number, v.vehicle_make, v.vehicle_colour, v.valid_until, v.owner_id,
                   o.full_name, o.category, o.matric_no, o.staff_no, o.faculty, o.contact,
                   (v.valid_until IS NOT NULL AND v.valid_until < CURDATE()) AS expired
            FROM REGISTERED_VEHICLE v
            JOIN REGISTERED_OWNER o ON o.owner_id = v.owner_id
            WHERE v.plate_number LIKE %s OR o.full_name LIKE %s
            ORDER BY o.full_name, v.plate_number
        """, (like, like))

    def get_vehicle(self, plate_number):
        rows = self._query("""
            SELECT v.plate_number, v.vehicle_make, v.vehicle_colour, v.valid_until, v.owner_id,
                   o.full_name, o.category, o.matric_no, o.staff_no, o.faculty, o.contact,
                   (v.valid_until IS NOT NULL AND v.valid_until < CURDATE()) AS expired
            FROM REGISTERED_VEHICLE v JOIN REGISTERED_OWNER o ON o.owner_id = v.owner_id
            WHERE v.plate_number = %s
        """, (plate_number,))
        return rows[0] if rows else None

    def save_vehicle(self, data, original_plate=None):
        """Creates or updates a vehicle and its owner. data keys follow the table columns."""
        owner = (data["full_name"], data.get("matric_no"), data.get("staff_no"), data["category"],
                 data.get("faculty"), data.get("contact"))
        vehicle = (data["plate_number"], data.get("vehicle_make"), data.get("vehicle_colour"),
                   data.get("valid_until"))
        existing = self.get_vehicle(original_plate or data["plate_number"])
        if existing:
            self._execute([
                ("""UPDATE REGISTERED_OWNER SET full_name=%s, matric_no=%s, staff_no=%s, category=%s,
                    faculty=%s, contact=%s WHERE owner_id=%s""", (*owner, existing["owner_id"])),
                ("""UPDATE REGISTERED_VEHICLE SET plate_number=%s, vehicle_make=%s, vehicle_colour=%s,
                    valid_until=%s WHERE plate_number=%s""", (*vehicle, existing["plate_number"])),
            ])
            return
        conn = self.connect()
        cursor = conn.cursor()
        try:
            cursor.execute("""INSERT INTO REGISTERED_OWNER (full_name, matric_no, staff_no, category, faculty, contact)
                              VALUES (%s, %s, %s, %s, %s, %s)""", owner)
            cursor.execute("""INSERT INTO REGISTERED_VEHICLE (plate_number, vehicle_make, vehicle_colour, valid_until, owner_id)
                              VALUES (%s, %s, %s, %s, %s)""", (*vehicle, cursor.lastrowid))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
            conn.close()

    def delete_vehicle(self, plate_number):
        """Removes a vehicle, and its owner if they have no other vehicle. Entry history is kept."""
        vehicle = self.get_vehicle(plate_number)
        if not vehicle:
            return False
        self._execute([
            ("DELETE FROM REGISTERED_VEHICLE WHERE plate_number = %s", (plate_number,)),
            ("""DELETE FROM REGISTERED_OWNER WHERE owner_id = %s AND NOT EXISTS
                (SELECT 1 FROM REGISTERED_VEHICLE WHERE owner_id = %s)""", (vehicle["owner_id"], vehicle["owner_id"])),
        ])
        return True

    # --- watchlist ---

    def list_watchlist(self):
        return self._query("SELECT plate_number, reason, added_at FROM WATCHLIST ORDER BY added_at DESC")

    def add_watchlist(self, plate_number, reason):
        self._execute([("""INSERT INTO WATCHLIST (plate_number, reason) VALUES (%s, %s)
                           ON DUPLICATE KEY UPDATE reason = VALUES(reason)""", (plate_number, reason))])

    def remove_watchlist(self, plate_number):
        self._execute([("DELETE FROM WATCHLIST WHERE plate_number = %s", (plate_number,))])


if __name__ == "__main__":
    # Test the database connection
    db = DatabaseHandler()
    db.ensure_schema()
    res = db.authorize_vehicle("BJT8558")
    if res:
        print(f"Database Match: Welcome {res['full_name']} ({res['category']}, {res['faculty']})")
    else:
        print("Vehicle not found in registry.")
