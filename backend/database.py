import sqlite3
from datetime import datetime

DB_NAME = "detections.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            latency_ms REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def log_detections(source: str, detections: list[dict], latency_ms: float):
    if not detections:
        return
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for det in detections:
        cursor.execute(
            "INSERT INTO detection_logs (timestamp, source, label, confidence, latency_ms) VALUES (?, ?, ?, ?, ?)",
            (now, source, det["label"], det["confidence"], round(latency_ms, 2))
        )
    conn.commit()
    conn.close()

def get_recent_logs(limit: int = 20):
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM detection_logs ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows