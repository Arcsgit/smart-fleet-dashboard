import streamlit as st
from streamlit_autorefresh import st_autorefresh
import requests
import pandas as pd
import math
import time
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Smart Fleet Dashboard", layout="wide")
st_autorefresh(interval=5000, limit=None, key="fleet_autorefresh")

FIREBASE_BASE = st.secrets.get(
    "FIREBASE_BASE",
    "https://smart-fleet-iot-9318a-default-rtdb.asia-southeast1.firebasedatabase.app"
)
VEHICLE_ID = st.secrets.get("VEHICLE_ID", "vehicle_01")
LIVE_URL = f"{FIREBASE_BASE}/fleet/{VEHICLE_ID}/live.json"
HISTORY_URL = f"{FIREBASE_BASE}/fleet/{VEHICLE_ID}/history.json"
TRIP_URL = f"{FIREBASE_BASE}/fleet/{VEHICLE_ID}/trip_status.json"

ROUTE_START = (15.364750, 75.123980)
ROUTE_END = (15.375000, 75.140000)
ROUTE_WAYPOINTS = [
    (15.364750, 75.123980),
    (15.365100, 75.124700),
    (15.365800, 75.126000),
    (15.366700, 75.127700),
    (15.367500, 75.129000),
    (15.368200, 75.130500),
    (15.369000, 75.132000),
    (15.370100, 75.133800),
    (15.371000, 75.135500),
    (15.372100, 75.137000),
    (15.373000, 75.138000),
    (15.374000, 75.139200),
    (15.375000, 75.140000),
]

ROUTE_CORRIDOR_METERS = 200
END_POINT_BUFFER_METERS = 150
FUEL_DROP_THRESHOLD = 3.0
ML_ANOMALY_STREAK = 2


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def perpendicular_distance_to_segment(lat, lon, lat1, lon1, lat2, lon2):
    R = 6371000
    mid_lat = math.radians((lat1 + lat2) / 2)
    px = math.radians(lon - lon1) * math.cos(mid_lat) * R
    py = math.radians(lat - lat1) * R
    ax = math.radians(lon2 - lon1) * math.cos(mid_lat) * R
    ay = math.radians(lat2 - lat1) * R
    seg_len_sq = ax**2 + ay**2
    if seg_len_sq == 0:
        return math.sqrt(px**2 + py**2)
    t = max(0, min(1, (px * ax + py * ay) / seg_len_sq))
    cx = t * ax
    cy = t * ay
    return math.sqrt((px - cx) ** 2 + (py - cy) ** 2)


def nearest_segment_distance_and_index(lat, lon, waypoints):
    min_dist = float("inf")
    best_idx = 0
    for i in range(len(waypoints) - 1):
        d = perpendicular_distance_to_segment(
            lat, lon,
            waypoints[i][0], waypoints[i][1],
            waypoints[i + 1][0], waypoints[i + 1][1],
        )
        if d < min_dist:
            min_dist = d
            best_idx = i
    return min_dist, best_idx


def fetch_json(url):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def put_json(url, payload):
    try:
        r = requests.put(url, json=payload, timeout=10)
        return r.status_code in (200, 204)
    except Exception:
        return False


def load_live():
    d = fetch_json(LIVE_URL)
    return d if isinstance(d, dict) else None


def load_history():
    d = fetch_json(HISTORY_URL)
    if not isinstance(d, dict):
        return pd.DataFrame()
    rows = [v for v in d.values() if isinstance(v, dict)]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if 'timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
        df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def load_trip_status():
    d = fetch_json(TRIP_URL)
    if isinstance(d, dict):
        return d
    return {
        "route_monitoring_active": False,
        "route_completed": False,
        "route_deviation_detected": False,
        "ml_anomaly_count": 0,
    }


def save_trip_status(status):
    return put_json(TRIP_URL, status)


@st.cache_resource
def train_route_model():
    normal_samples = []
    for i, (lat, lon) in enumerate(ROUTE_WAYPOINTS):
        speed = 18 + (i % 5) * 4
        dist_to_route = 0.0
        dist_to_dest = haversine(lat, lon, ROUTE_END[0], ROUTE_END[1])
        progress = i / max(1, (len(ROUTE_WAYPOINTS) - 1))
        normal_samples.append([dist_to_route, dist_to_dest, progress, speed])
        normal_samples.append([5.0, dist_to_dest, progress, speed + 2])
        normal_samples.append([12.0, dist_to_dest, progress, max(0, speed - 2)])
    df = pd.DataFrame(normal_samples, columns=["dist_route", "dist_dest", "progress", "speed"])
    model = IsolationForest(contamination=0.15, random_state=42)
    model.fit(df)
    return model


def detect_fuel_theft(df):
    if df.empty or 'fuel' not in df.columns or len(df) < 2:
        return False, "Need more history samples"
    prev = df.iloc[-2]
    curr = df.iloc[-1]
    drop = float(prev.get('fuel', 0)) - float(curr.get('fuel', 0))
    speed = float(curr.get('speed', 0))
    engine = int(curr.get('engine', 0))
    if drop >= FUEL_DROP_THRESHOLD and speed == 0 and engine == 0:
        return True, f"Sudden {drop:.1f}% fuel drop — engine OFF, vehicle stationary"
    return False, f"Normal (last drop: {max(drop, 0):.2f}%)"


def detect_route_deviation_ml(live, trip_status, model):
    if not trip_status.get("route_monitoring_active", False):
        return False, "Route monitoring not started", None, False, trip_status

    if not live:
        return False, "No live data", None, False, trip_status

    lat = float(live.get("lat", 0))
    lon = float(live.get("lon", 0))
    speed = float(live.get("speed", 0))
    if lat == 0 and lon == 0:
        return False, "No valid GPS fix yet", None, False, trip_status

    end_dist = haversine(lat, lon, ROUTE_END[0], ROUTE_END[1])
    if end_dist <= END_POINT_BUFFER_METERS:
        updated = dict(trip_status)
        updated["route_monitoring_active"] = False
        updated["route_completed"] = True
        updated["route_completed_at"] = int(time.time())
        save_trip_status(updated)
        return False, f"Destination reached within {end_dist:.0f} m buffer", 0, True, updated

    route_dist, segment_idx = nearest_segment_distance_and_index(lat, lon, ROUTE_WAYPOINTS)
    progress = segment_idx / max(1, (len(ROUTE_WAYPOINTS) - 2))
    features = [[route_dist, end_dist, progress, speed]]
    pred = int(model.predict(features)[0])

    updated = dict(trip_status)
    anomaly_count = int(updated.get("ml_anomaly_count", 0))

    off_route_by_rule = route_dist > ROUTE_CORRIDOR_METERS
    off_route_by_ml = pred == -1

    if off_route_by_rule or off_route_by_ml:
        anomaly_count += 1
    else:
        anomaly_count = 0

    updated["ml_anomaly_count"] = anomaly_count

    if anomaly_count >= ML_ANOMALY_STREAK and not updated.get("route_deviation_detected", False):
        updated["route_deviation_detected"] = True
        updated["route_deviation_at"] = int(time.time())
        updated["route_deviation_distance"] = route_dist
        updated["route_deviation_reason"] = "Isolation Forest anomaly + route corridor breach" if off_route_by_rule else "Isolation Forest route anomaly"
        save_trip_status(updated)

    if updated.get("route_deviation_detected", False):
        msg = f"Deviation detected during this trip. Current distance from route: {route_dist:.0f} m"
        if anomaly_count > 0 and not off_route_by_rule and not off_route_by_ml:
            msg += " | vehicle has partially returned near route"
        save_trip_status(updated)
        return True, msg, route_dist, False, updated

    save_trip_status(updated)
    return False, f"On route — {route_dist:.0f} m from route center line", route_dist, False, updated


st.title("Smart Fleet Dashboard")
st.caption("ESP32 + GPS + OBD + Firebase + ML-based route deviation")

live = load_live()
history = load_history()
trip_status = load_trip_status()
model = train_route_model()

if not live:
    st.error("No live data found. Make sure ESP32 is running and uploading to Firebase.")
    st.stop()

st.subheader("Route Monitoring Control")
col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])

with col_btn1:
    if st.button("Start Route Monitoring"):
        new_status = {
            "route_monitoring_active": True,
            "route_started_at": int(time.time()),
            "route_completed": False,
            "route_completed_at": None,
            "route_deviation_detected": False,
            "route_deviation_at": None,
            "route_deviation_distance": None,
            "route_deviation_reason": None,
            "ml_anomaly_count": 0,
            "route_start": {"lat": ROUTE_START[0], "lon": ROUTE_START[1]},
            "route_end": {"lat": ROUTE_END[0], "lon": ROUTE_END[1]},
        }
        save_trip_status(new_status)
        st.success("Route deviation monitoring started")
        st.rerun()

with col_btn2:
    if st.button("Reset Route Monitoring"):
        new_status = {
            "route_monitoring_active": False,
            "route_started_at": None,
            "route_completed": False,
            "route_completed_at": None,
            "route_deviation_detected": False,
            "route_deviation_at": None,
            "route_deviation_distance": None,
            "route_deviation_reason": None,
            "ml_anomaly_count": 0,
            "route_start": {"lat": ROUTE_START[0], "lon": ROUTE_START[1]},
            "route_end": {"lat": ROUTE_END[0], "lon": ROUTE_END[1]},
        }
        save_trip_status(new_status)
        st.warning("Route monitoring reset")
        st.rerun()

with col_btn3:
    if trip_status.get("route_monitoring_active", False):
        st.info("Route monitoring is ACTIVE")
    elif trip_status.get("route_completed", False):
        st.success("Route monitoring completed automatically")
    else:
        st.info("Route monitoring is not active")

st.write(f"**ML model:** Isolation Forest")
st.write(f"**Route corridor threshold:** {ROUTE_CORRIDOR_METERS} meters")
st.write(f"**Destination buffer:** {END_POINT_BUFFER_METERS} meters")
st.write(f"**Consecutive anomaly points needed:** {ML_ANOMALY_STREAK}")

fuel_alert, fuel_msg = detect_fuel_theft(history)
route_alert, route_msg, route_dist, reached_end, trip_status = detect_route_deviation_ml(live, trip_status, model)

st.subheader("Alerts")
col_a1, col_a2 = st.columns(2)
with col_a1:
    if fuel_alert:
        st.error(f"Fuel Theft Alert: {fuel_msg}")
    else:
        st.success(f"Fuel Status: {fuel_msg}")
with col_a2:
    if trip_status.get("route_deviation_detected", False):
        st.error(f"Route Deviation Alert: {route_msg}")
        st.write(f"**Deviation reason:** {trip_status.get('route_deviation_reason', 'N/A')}")
    elif trip_status.get("route_completed", False):
        st.success("Route Status: Destination reached, monitoring completed")
    elif trip_status.get("route_monitoring_active", False):
        st.success(f"Route Status: {route_msg}")
    else:
        st.info("Route Status: Monitoring not started")

st.divider()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Speed", f"{int(live.get('speed', 0))} km/h")
c2.metric("RPM", f"{int(live.get('rpm', 0))}")
c3.metric("Fuel", f"{float(live.get('fuel', 0)):.1f}%")
c4.metric("Engine", "ON 🟢" if int(live.get('engine', 0)) == 1 else "OFF 🔴")

st.divider()

st.subheader("Live Location and Route")
lat = float(live.get('lat', 0))
lon = float(live.get('lon', 0))
col_m1, col_m2 = st.columns([2, 1])
with col_m1:
    if lat != 0 or lon != 0:
        map_data = pd.DataFrame({
            "lat": [lat] + [p[0] for p in ROUTE_WAYPOINTS],
            "lon": [lon] + [p[1] for p in ROUTE_WAYPOINTS],
        })
        st.map(map_data, zoom=13)
    else:
        st.info("Waiting for GPS fix...")
with col_m2:
    st.write(f"**Latitude:** {lat:.6f}")
    st.write(f"**Longitude:** {lon:.6f}")
    st.write(f"**GPS Speed:** {float(live.get('gps_speed', 0)):.1f} km/h")
    st.write(f"**Route Start:** {ROUTE_START}")
    st.write(f"**Route End:** {ROUTE_END}")
    if route_dist is not None:
        st.write(f"**Distance from route:** {route_dist:.0f} m")
    end_dist = haversine(lat, lon, ROUTE_END[0], ROUTE_END[1]) if (lat != 0 or lon != 0) else None
    if end_dist is not None:
        st.write(f"**Distance to destination:** {end_dist:.0f} m")
    st.write(f"**Current anomaly streak:** {trip_status.get('ml_anomaly_count', 0)}")
    st.write(f"**Deviation detected in trip:** {'Yes' if trip_status.get('route_deviation_detected', False) else 'No'}")

st.divider()

st.subheader("History Charts")
if history.empty:
    st.info("No history yet. Make sure firebase_history_logger.py is running.")
else:
    chart1, chart2 = st.columns(2)
    with chart1:
        st.write("**Speed (km/h)**")
        if 'speed' in history.columns and 'datetime' in history.columns:
            st.line_chart(history.set_index('datetime')['speed'])
    with chart2:
        st.write("**Fuel Level (%)**")
        if 'fuel' in history.columns and 'datetime' in history.columns:
            st.line_chart(history.set_index('datetime')['fuel'])

    st.subheader("Recent Records")
    display_cols = [c for c in ['datetime', 'lat', 'lon', 'gps_speed', 'speed', 'rpm', 'fuel', 'engine'] if c in history.columns]
    st.dataframe(history[display_cols].tail(20), use_container_width=True)
