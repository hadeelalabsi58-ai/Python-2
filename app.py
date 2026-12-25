import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, render_template, request, redirect, url_for, flash
from detector import load_model, analyze_url

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "scan_history.db"
MODEL, METRICS, FEATURE_NAMES = load_model()
app = Flask(__name__)
app.secret_key = "change-this-local-secret-key"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            result TEXT NOT NULL,
            confidence REAL NOT NULL,
            reasons TEXT NOT NULL,
            scanned_at TEXT NOT NULL
        )""")


initialize_database()


def valid_url(value):
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc) and "." in parsed.netloc


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        url = request.form.get("url", "").strip()
        if not valid_url(url):
            flash("أدخِل رابطاً صحيحاً يبدأ بـ http:// أو https://", "error")
        else:
            result = analyze_url(url, MODEL, FEATURE_NAMES)
            with get_connection() as connection:
                connection.execute(
                    "INSERT INTO scans (url, result, confidence, reasons, scanned_at) VALUES (?, ?, ?, ?, ?)",
                    (url, result["label"], result["confidence"], " | ".join(result["reasons"]), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                )
    return render_template("index.html", result=result, metrics=METRICS)


@app.route("/history")
def history():
    with get_connection() as connection:
        scans = connection.execute("SELECT * FROM scans ORDER BY id DESC").fetchall()
    return render_template("history.html", scans=scans)


@app.route("/history/clear", methods=["POST"])
def clear_history():
    with get_connection() as connection:
        connection.execute("DELETE FROM scans")
    flash("تم مسح سجل الفحوصات.", "success")
    return redirect(url_for("history"))


if __name__ == "__main__":
    app.run(debug=True)
