import streamlit as st
import requests
import pandas as pd
import math

st.set_page_config(page_title="Smart Fleet Dashboard", layout="wide")

FIREBASE_BASE = st.secrets.get("FIREBASE_BASE", "https://smart-fleet-iot-9318a-default-rtdb.asia-southeast1.firebasedatabase.app")
VEHICLE_ID = st.secrets.get("VEHICLE_ID", "vehicle_01")
LIVE_URL = f"{FIREBASE_BASE}/fleet/{VEHICLE_ID}/live.json"
HISTORY_URL = f"{FIREBASE_BASE}/fleet/{VEHICLE_ID}/history.json"

DEFAULT_ROUTE = [
    (15.364750, 75.123980),
    (15.365200, 75.125000),
    (15.366000, 75.126500),
    (15.367000, 75.128000),
]
ALLOWED_DISTANCE_METERS = 200
FUEL_DROP_ALERT = 3.0


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def nearest_route_distance(lat, lon, route):
    return min(haversine(lat, lon, rlat, rlon) for rlat, rlon in route)


def fetch_json(url):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def load_live():
    data = fetch_json(LIVE_URL)
    return data if isinstance(data, dict) else None


def load_history():
    data = fetch_json(HISTORY_URL)
    if not isinstance(data, dict):
        return pd.DataFrame()
    rows = []
    for _, v in data.items():
        if isinstance(v, dict):
            rows.append(v)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if 'timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
        df = df.sort_values('timestamp')
    return df


def detect_fuel_theft(df):
    if df.empty or 'fuel' not in df.columns:
        return False, "No history"
    recent = df.tail(2)
    if len(recent) < 2:
        return False, "Need more samples"
    prev = recent.iloc[0]
    curr = recent.iloc[1]
    fuel_drop = float(prev.get('fuel', 0)) - float(curr.get('fuel', 0))
    speed = float(curr.get('speed', 0))
    engine = int(curr.get('engine', 0))
    if fuel_drop >= FUEL_DROP_ALERT and speed == 0 and engine == 0:
        return True, f"Sudden fuel drop of {fuel_drop:.1f}% while vehicle stopped and engine OFF"
    return False, "Normal"


def detect_route_deviation(live):
    if not live:
        return False, "No live data", None
    lat = float(live.get('lat', 0))
    lon = float(live.get('lon', 0))
    if lat == 0 and lon == 0:
        return False, "No valid GPS", None
    dist = nearest_route_distance(lat, lon, DEFAULT_ROUTE)
    if dist > ALLOWED_DISTANCE_METERS:
        return True, f"Vehicle is {dist:.0f} m away from route", dist
    return False, f"Within route corridor ({dist:.0f} m)", dist


st.title("Smart Fleet Dashboard")
st.caption("ESP32 + GPS + OBD + Firebase + Streamlit Cloud")

col_top1, col_top2 = st.columns([1, 1])
with col_top1:
    if st.button("Refresh data"):
        st.rerun()
with col_top2:
    st.write("Vehicle ID:", VEHICLE_ID)

live = load_live()
history = load_history()

if not live:
    st.error("No live data found in Firebase. Check /fleet/vehicle_01/live.json")
    st.stop()

fuel_alert, fuel_msg = detect_fuel_theft(history)
route_alert, route_msg, route_dist = detect_route_deviation(live)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Speed", f"{int(live.get('speed', 0))} km/h")
c2.metric("RPM", f"{int(live.get('rpm', 0))}")
c3.metric("Fuel", f"{float(live.get('fuel', 0)):.1f}%")
c4.metric("Engine", "ON" if int(live.get('engine', 0)) == 1 else "OFF")

st.subheader("Current Location")
lat = float(live.get('lat', 0))
lon = float(live.get('lon', 0))
st.write(f"Latitude: {lat:.6f} | Longitude: {lon:.6f} | GPS Speed: {float(live.get('gps_speed', 0)):.1f} km/h")
if lat != 0 or lon != 0:
    map_df = pd.DataFrame({"lat": [lat], "lon": [lon]})
    st.map(map_df, zoom=12)

st.subheader("Alerts")
if fuel_alert:
    st.error(f"Fuel Theft Alert: {fuel_msg}")
else:
    st.success(f"Fuel Status: {fuel_msg}")

if route_alert:
    st.error(f"Route Deviation Alert: {route_msg}")
else:
    st.success(f"Route Status: {route_msg}")

st.subheader("Recent History")
if history.empty:
    st.info("History is empty. Run the Firebase history logger or push history directly.")
else:
    display_cols = [c for c in ['datetime', 'lat', 'lon', 'gps_speed', 'speed', 'rpm', 'fuel', 'engine'] if c in history.columns]
    st.dataframe(history[display_cols].tail(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if 'speed' in history.columns and 'datetime' in history.columns:
            st.line_chart(history.set_index('datetime')['speed'])
    with col2:
        if 'fuel' in history.columns and 'datetime' in history.columns:
            st.line_chart(history.set_index('datetime')['fuel'])
