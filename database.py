import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
DB_PATH = "campus_telemetry.db"


def now_ist() -> datetime:
    """Returns current naive datetime in IST for clean SQLite storage."""
    return datetime.now(IST).replace(tzinfo=None)


COLUMNS = [
    "Timestamp",
    "Zone_ID",
    "Zone_Name",
    "Zone_Type",
    "Edge_Camera_Headcount",
    "Doorway_PIR_Net_Count",
    "Ambient_Noise_dB",
    "CO2_Level_ppm",
    "Active_WiFi_Connections",
    "Estimated_Footfall",
    "Max_Seating_Capacity",
    "Seating_Utilization_Pct",
    "Total_Power_kW",
    "HVAC_Power_kW",
    "Lighting_Power_kW",
    "Temperature_Celsius",
    "Air_Quality_Index_AQI",
    "HVAC_Mode",
    "Lighting_Intensity_Pct",
    "Anomaly_Type",
    "Risk_Score",
]


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            Timestamp TEXT,
            Zone_ID TEXT,
            Zone_Name TEXT,
            Zone_Type TEXT,
            Edge_Camera_Headcount INTEGER,
            Doorway_PIR_Net_Count INTEGER,
            Ambient_Noise_dB REAL,
            CO2_Level_ppm INTEGER,
            Active_WiFi_Connections INTEGER,
            Estimated_Footfall INTEGER,
            Max_Seating_Capacity INTEGER,
            Seating_Utilization_Pct REAL,
            Total_Power_kW REAL,
            HVAC_Power_kW REAL,
            Lighting_Power_kW REAL,
            Temperature_Celsius REAL,
            Air_Quality_Index_AQI INTEGER,
            HVAC_Mode TEXT,
            Lighting_Intensity_Pct INTEGER,
            Anomaly_Type TEXT,
            Risk_Score INTEGER
        )
    """)
    conn.commit()
    conn.close()


def insert_records(records: list[dict], max_rows: int = 5000):
    if not records:
        return
    conn = get_connection()
    cursor = conn.cursor()
    placeholders = ", ".join(["?"] * len(COLUMNS))
    col_names = ", ".join(COLUMNS)
    values = [tuple(r[col] for col in COLUMNS) for r in records]

    cursor.executemany(
        f"INSERT INTO telemetry ({col_names}) VALUES ({placeholders})",
        values,
    )

    cursor.execute(
        """
        DELETE FROM telemetry
        WHERE id NOT IN (
            SELECT id FROM telemetry ORDER BY id DESC LIMIT ?
        )
        """,
        (max_rows,),
    )
    conn.commit()
    conn.close()


def get_row_count() -> int:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM telemetry")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def fetch_telemetry_by_hours(hours: float) -> pd.DataFrame:
    """Fetches all telemetry records within the last `hours` from current IST."""
    cutoff = (now_ist() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    query = f"""
        SELECT {", ".join(COLUMNS)}
        FROM telemetry
        WHERE Timestamp >= ?
        ORDER BY Timestamp ASC
    """
    df = pd.read_sql_query(query, conn, params=(cutoff,))
    conn.close()
    if not df.empty:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df