import sqlite3
import os

# Project Root Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'database', 'sleep_health.db')

def init_db():
    try:
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                gender TEXT,
                age INTEGER,
                occupation TEXT,
                sleep_duration REAL,
                quality_of_sleep INTEGER,
                physical_activity_level INTEGER,
                stress_level INTEGER,
                bmi_category TEXT,
                heart_rate INTEGER,
                daily_steps INTEGER,
                systolic INTEGER,
                diastolic INTEGER,
                prediction TEXT,
                confidence REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        conn.close()
        print(f"Database initialized at {DB_PATH}")
    except Exception as e:
        print(f"Error initializing database: {e}")

def save_prediction(data, prediction, confidence):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO predictions (
                gender, age, occupation, sleep_duration, quality_of_sleep, 
                physical_activity_level, stress_level, bmi_category, 
                heart_rate, daily_steps, systolic, diastolic, 
                prediction, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data['Gender'], data['Age'], data['Occupation'], data['Sleep Duration'],
            data['Quality of Sleep'], data['Physical Activity Level'], data['Stress Level'],
            data['BMI Category'], data['Heart Rate'], data['Daily Steps'],
            data['Systolic'], data['Diastolic'], prediction, confidence
        ))
        conn.commit()
        conn.close()
        print("Prediction saved to database.")
    except Exception as e:
        print(f"Error saving prediction: {e}")
        raise e

def get_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 20')
        columns = [column[0] for column in cursor.description]
        results = [dict(zip(columns, row)) for row in cursor.fetchall()]
        conn.close()
        return results
    except Exception as e:
        print(f"Error fetching history: {e}")
        return []

