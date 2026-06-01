# Smart Fleet Dashboard - Streamlit Cloud

This app reads vehicle data from Firebase Realtime Database and shows:
- Live speed, RPM, fuel, engine status
- Current GPS location
- Route deviation alert
- Fuel theft alert
- Recent history charts

## Files
- `app.py` - Streamlit dashboard
- `requirements.txt` - Python dependencies

## Deploy on Streamlit Community Cloud

### 1. Create GitHub repository
Create a new GitHub repo, for example: `smart-fleet-dashboard`

### 2. Upload these files
Upload:
- `app.py`
- `requirements.txt`

### 3. Go to Streamlit Cloud
Open: https://share.streamlit.io/ or https://streamlit.io/cloud

### 4. Connect GitHub
Sign in with GitHub and authorize Streamlit.

### 5. Deploy app
Choose:
- Repository: your repo
- Branch: `main`
- Main file path: `app.py`

### 6. Add secrets
In Streamlit app settings, open **Secrets** and add:

```toml
FIREBASE_BASE = "https://smart-fleet-iot-9318a-default-rtdb.asia-southeast1.firebasedatabase.app"
VEHICLE_ID = "vehicle_01"
```

### 7. Save and redeploy
After redeploy, Streamlit gives you a public URL.
You can open it from any laptop, phone, different WiFi, or different IP.

## Local Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Firebase paths used
- `/fleet/vehicle_01/live.json`
- `/fleet/vehicle_01/history.json`
