"""
DB for configurations storage and retrieval
"""

import sqlite3
import pandas as pd
from datetime import datetime
import uuid

DB_NAME = 'test.db'

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS configurations
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  uuid TEXT NOT NULL UNIQUE,
                  name TEXT NOT NULL UNIQUE,
                  config TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

def save_config(name, config):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    config_uuid = str(uuid.uuid4())
    try:
        c.execute("INSERT INTO configurations (uuid, name, config) VALUES (?, ?, ?)", (config_uuid, name, config))
        conn.commit()
        conn.close()
        return True, None
    except sqlite3.IntegrityError:
        conn.close()
        return False, "A configuration with this name already exists."

def update_config(name, config):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    config_uuid = str(uuid.uuid4())
    try:
        c.execute("UPDATE configurations SET uuid=?, config=?, created_at=CURRENT_TIMESTAMP WHERE name=?", (config_uuid, config, name))
        if c.rowcount == 0:
            conn.close()
            return False, "No configuration found with this name."
        conn.commit()
        conn.close()
        return True, None
    except sqlite3.Error as e:
        conn.close()
        return False, f"An error occurred: {str(e)}"

def get_all_configs():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT name, config, created_at FROM configurations ORDER BY created_at DESC", conn)
    conn.close()
    return df

def get_config_by_name(name):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT config FROM configurations WHERE name=?", (name,))
    result = c.fetchone()
    conn.close()
    return result[0] if result else None
