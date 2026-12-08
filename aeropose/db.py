"""SQLite session store (scores, deviations, progress)."""
import sqlite3, json, time

SCHEMA = """CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT, exercise TEXT, ts REAL,
  overall REAL, tempo_ratio REAL, report_json TEXT)"""


def _conn(path):
    c = sqlite3.connect(path); c.execute(SCHEMA); return c


def save_session(path, user, exercise, rep):
    with _conn(path) as c:
        c.execute("INSERT INTO sessions(user,exercise,ts,overall,tempo_ratio,report_json) VALUES(?,?,?,?,?,?)",
                  (user, exercise, time.time(), rep["overall_score"], rep["timing"]["tempo_ratio"], json.dumps(rep)))


def history(path, user):
    with _conn(path) as c:
        return c.execute("SELECT ts, exercise, overall, tempo_ratio FROM sessions WHERE user=? ORDER BY ts", (user,)).fetchall()
