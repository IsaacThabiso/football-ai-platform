import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'football.db')

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    conn.execute('''CREATE TABLE IF NOT EXISTS teams (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        short_name TEXT,
        country TEXT
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS matches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        external_id TEXT UNIQUE,
        home_team_id INTEGER,
        away_team_id INTEGER,
        match_date TEXT,
        league TEXT,
        season TEXT,
        status TEXT,
        home_score INTEGER,
        away_score INTEGER,
        match_data TEXT
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER,
        model_name TEXT,
        model_version TEXT,
        prediction_type TEXT,
        predicted_probability REAL,
        confidence_score REAL,
        explanation TEXT,
        created_at TEXT
    )''')
    conn.commit()
    conn.close()
