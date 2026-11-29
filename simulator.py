import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from database import init_db, insert_records, get_row_count, now_ist

ZONES = [
    {
        "Zone_ID": "Z-CB-101",
        "Zone_Name": "Central Block",
        "Zone_Type": "Academic",
        "Max_Seating_Capacity": 600,
        "Base_Noise": 48.0,
        "Base_Power": 45.0,
    },
    {
        "Zone_ID": "Z-RD-201",
        "Zone_Name": "R&D Block",
        "Zone_Type": "Academic",
        "Max_Seating_Capacity": 400,
        "Base_Noise": 44.0,
        "Base_Power": 38.0,
    },
    {
        "Zone_ID": "Z-KC-301",
        "Zone_Name": "Knowledge Centre (Library)",
        "Zone_Type": "Library",
        "Max_Seating_Capacity": 450,
        "Base_Noise": 32.0,
        "Base_Power": 35.0,
    },
    {
        "Zone_ID": "Z-MC-401",
        "Zone_Name": "Main Cafeteria",
        "Zone_Type": "Recreation",
        "Max_Seating_Capacity": 350,
        "Base_Noise": 58.0,
        "Base_Power": 40.0,
    },
    {
        "Zone_ID": "Z-MA-501",
        "Zone_Name": "Main Auditorium",
        "Zone_Type": "Event",
        "Max_Seating_Capacity": 800,
        "Base_Noise": 42.0,
        "Base_Power": 50.0,
    },
]


def is_university_holiday(ts: datetime) -> tuple[bool, str]:
    """Returns (True, reason) if the date is a Sunday or 3rd Saturday."""
    if ts.weekday() == 6:
        return True, "Sunday (University Closed)"
    if ts.weekday() == 5 and 15 <= ts.day <= 21:
        return True, "3rd Saturday (University Closed)"
    return False, ""


def get_campus_status(ts: datetime) -> str:
    """Returns a human-readable open/closed status for the dashboard header."""
    is_hol, reason = is_university_holiday(ts)
    if is_hol:
        return f"Closed — {reason}"
    if ts.hour >= 21 or ts.hour < 7:
        return "Closed — After Hours (9:00 PM – 7:00 AM)"
    return "Open — Regular Campus Hours"


def _get_target_utilization(zone_name: str, scenario: str, hour: int) -> float:
    if scenario == "9:00 AM Lecture Peak":
        return {
            "Central Block": 0.88,
            "R&D Block": 0.82,
            "Knowledge Centre (Library)": 0.45,
            "Main Cafeteria": 0.35,
            "Main Auditorium": 0.20,
        }[zone_name]

    if scenario == "1:00 PM Cafeteria Rush":
        return {
            "Central Block": 0.30,
            "R&D Block": 0.25,
            "Knowledge Centre (Library)": 0.55,
            "Main Cafeteria": 0.95,
            "Main Auditorium": 0.15,
        }[zone_name]

    if scenario == "5:30 PM Energy Anomaly":
        return {
            "Central Block": 0.10,
            "R&D Block": 0.08,
            "Knowledge Centre (Library)": 0.60,
            "Main Cafeteria": 0.30,
            "Main Auditorium": 0.05,
        }[zone_name]

    if 7 <= hour < 12:
        return 0.78 if zone_name in ("Central Block", "R&D Block") else 0.40
    elif 12 <= hour < 14:
        return 0.90 if zone_name == "Main Cafeteria" else 0.35
    elif 14 <= hour < 17:
        return 0.72 if zone_name in ("Central Block", "R&D Block", "Knowledge Centre (Library)") else 0.30
    elif 17 <= hour < 21:
        return 0.50 if zone_name == "Knowledge Centre (Library)" else 0.14
    else:
        return 0.0


def _build_tick_records(
    scenario: str,
    timestamp: datetime,
    overcrowd_threshold: float = 85.0,
) -> list[dict]:
    """Creates 5 zone records for a single timestamp without touching the DB."""
    ts_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    records = []

    is_hol, _ = is_university_holiday(timestamp)
    is_campus_closed = (
        scenario == "After-Hours / Empty Campus"
        or (
            scenario == "Live System Clock"
            and (is_hol or timestamp.hour >= 21 or timestamp.hour < 7)
        )
    )

    for zone in ZONES:
        cap = zone["Max_Seating_Capacity"]

        if is_campus_closed:
            edge_cam = 0
            pir_net = 0
            wifi_conn = 0
            est_footfall = 0
            util_pct = 0.0
            # Environmental baseline for empty campus
            noise_dB = round(zone["Base_Noise"] + random.uniform(-1.5, 1.5), 1)
            co2_ppm = int(410 + random.randint(-15, 20))
        else:
            target_ratio = _get_target_utilization(zone["Zone_Name"], scenario, timestamp.hour)
            actual_ratio = float(np.clip(target_ratio + np.random.normal(0, 0.04), 0.0, 0.99))
            true_people = int(cap * actual_ratio)

            # Physical sensors with realistic measurement noise
            edge_cam = max(0, int(true_people + np.random.normal(0, max(2, true_people * 0.03))))
            pir_net = max(0, int(true_people + np.random.normal(0, max(3, true_people * 0.06))))
            wifi_conn = max(0, int(true_people * random.uniform(0.45, 0.70)))  # kept for display only

            # Environmental sensors derived directly from true occupancy (no circular dependency)
            true_util_pct = actual_ratio * 100.0
            noise_dB = round(zone["Base_Noise"] + (true_util_pct * 0.28) + random.uniform(-2.0, 2.5), 1)
            co2_ppm = int(410 + (true_util_pct * 7.5) + random.randint(-20, 35))

            # Normalise CO₂ and acoustic readings to headcount equivalents for fusion
            co2_headcount = max(0, int((co2_ppm - 410) / 7.5 / 100.0 * cap))
            acoustic_headcount = max(0, int((noise_dB - zone["Base_Noise"]) / 0.28 / 100.0 * cap))

            # Privacy-first sensor fusion — Wi-Fi removed, environmental sensors promoted
            # Formula: 0.55(Edge Cam) + 0.30(PIR) + 0.10(CO₂ norm) + 0.05(Acoustic norm)
            est_footfall = int(round(
                edge_cam * 0.55
                + pir_net * 0.30
                + co2_headcount * 0.10
                + acoustic_headcount * 0.05
            ))
            util_pct = round(min((est_footfall / cap) * 100.0, 100.0), 1)

        temp_c = round(21.5 + (util_pct * 0.045) + random.uniform(-0.4, 0.6), 1)
        aqi = int(np.clip(35 + (co2_ppm - 400) * 0.14 + random.randint(-5, 8), 20, 220))

        force_waste = (
            scenario == "5:30 PM Energy Anomaly"
            and zone["Zone_Name"] in ("Central Block", "R&D Block")
        ) or (
            not is_campus_closed
            and util_pct < 18.0
            and timestamp.hour >= 17
            and random.random() < 0.12
        )

        if force_waste:
            hvac_mode = "ON"
            hvac_kw = round(zone["Base_Power"] * random.uniform(2.6, 3.2), 2)
            light_pct = random.randint(85, 100)
            light_kw = round(zone["Base_Power"] * 0.75, 2)
        elif is_campus_closed:
            hvac_mode = "OFF"
            hvac_kw = round(random.uniform(1.0, 3.0), 2)
            light_pct = 10
            light_kw = round(zone["Base_Power"] * 0.08, 2)
        else:
            if util_pct > 25.0:
                hvac_mode = "ON"
                hvac_kw = round(zone["Base_Power"] * (1.0 + (util_pct / 55.0)) + random.uniform(-3, 4), 2)
                light_pct = int(np.clip(50 + util_pct * 0.5, 50, 100))
                light_kw = round(zone["Base_Power"] * (0.35 + util_pct / 200.0), 2)
            elif util_pct > 10.0:
                hvac_mode = "ECO_MODE"
                hvac_kw = round(zone["Base_Power"] * 0.65 + random.uniform(-2, 2), 2)
                light_pct = 40
                light_kw = round(zone["Base_Power"] * 0.25, 2)
            else:
                hvac_mode = "OFF"
                hvac_kw = round(random.uniform(2.0, 6.0), 2)
                light_pct = 15
                light_kw = round(zone["Base_Power"] * 0.12, 2)

        total_kw = round(hvac_kw + light_kw, 2)

        anomaly = "None"
        risk_score = 1
        if util_pct >= overcrowd_threshold:
            anomaly = "Overcrowding"
            risk_score = int(np.clip(7 + (util_pct - overcrowd_threshold) / 5, 7, 10))
        elif util_pct < 20.0 and hvac_kw > 90.0:
            anomaly = "Energy_Waste"
            risk_score = 8
        elif co2_ppm > 1050 or aqi > 130:
            anomaly = "Poor_Air_Quality"
            risk_score = 6
        else:
            risk_score = max(1, int(util_pct // 20))

        records.append({
            "Timestamp": ts_str,
            "Zone_ID": zone["Zone_ID"],
            "Zone_Name": zone["Zone_Name"],
            "Zone_Type": zone["Zone_Type"],
            "Edge_Camera_Headcount": edge_cam,
            "Doorway_PIR_Net_Count": pir_net,
            "Ambient_Noise_dB": noise_dB,
            "CO2_Level_ppm": co2_ppm,
            "Active_WiFi_Connections": wifi_conn,
            "Estimated_Footfall": est_footfall,
            "Max_Seating_Capacity": cap,
            "Seating_Utilization_Pct": util_pct,
            "Total_Power_kW": total_kw,
            "HVAC_Power_kW": hvac_kw,
            "Lighting_Power_kW": light_kw,
            "Temperature_Celsius": temp_c,
            "Air_Quality_Index_AQI": aqi,
            "HVAC_Mode": hvac_mode,
            "Lighting_Intensity_Pct": light_pct,
            "Anomaly_Type": anomaly,
            "Risk_Score": risk_score,
        })
    return records


def generate_live_tick(overcrowd_threshold: float = 85.0) -> list[dict]:
    """Generates a live tick for the current IST time and saves to SQLite."""
    records = _build_tick_records("Live System Clock", now_ist(), overcrowd_threshold)
    insert_records(records)
    return records


def generate_static_scenario_df(
    scenario: str,
    time_horizon: str = "Past 24 Hours",
    overcrowd_threshold: float = 85.0,
) -> pd.DataFrame:
    """Generates a reproducible scenario dataset scaled to the selected Time Horizon."""
    rng_seed = {
        "9:00 AM Lecture Peak": 101,
        "1:00 PM Cafeteria Rush": 202,
        "5:30 PM Energy Anomaly": 303,
        "After-Hours / Empty Campus": 404,
    }[scenario]
    random.seed(rng_seed)
    np.random.seed(rng_seed)

    base_hour = {
        "9:00 AM Lecture Peak": 9,
        "1:00 PM Cafeteria Rush": 13,
        "5:30 PM Energy Anomaly": 17,
        "After-Hours / Empty Campus": 23,
    }[scenario]
    base_min = 30 if scenario == "5:30 PM Energy Anomaly" else 0

    all_rows = []
    current_ist = now_ist()
    if time_horizon == "Past 7 Days (1 Week)":
        for d in range(7, 0, -1):
            day_anchor = (current_ist - timedelta(days=d)).replace(
                hour=base_hour, minute=base_min, second=0, microsecond=0
            )
            for offset in (-15, 0, 15):
                ts = day_anchor + timedelta(minutes=offset)
                all_rows.extend(_build_tick_records(scenario, ts, overcrowd_threshold))
    else:
        anchor = (current_ist - timedelta(days=1)).replace(
            hour=base_hour, minute=base_min, second=0, microsecond=0
        )
        for i in range(20, 0, -1):
            ts = anchor - timedelta(minutes=i)
            all_rows.extend(_build_tick_records(scenario, ts, overcrowd_threshold))

    random.seed()
    np.random.seed()

    df = pd.DataFrame(all_rows)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


def ensure_seeded():
    """Seeds 7 days of past hourly data + last 30 mins of live ticks in IST."""
    init_db()
    if get_row_count() == 0:
        now = now_ist()
        bulk_records = []

        for h in range(168, 0, -1):
            past_ts = now - timedelta(hours=h)
            bulk_records.extend(_build_tick_records("Live System Clock", past_ts))

        for m in range(30, 0, -1):
            past_ts = now - timedelta(minutes=m)
            bulk_records.extend(_build_tick_records("Live System Clock", past_ts))

        insert_records(bulk_records, max_rows=5000)


if __name__ == "__main__":
    ensure_seeded()
    print(f"Database initialized in IST! Total rows: {get_row_count()}")