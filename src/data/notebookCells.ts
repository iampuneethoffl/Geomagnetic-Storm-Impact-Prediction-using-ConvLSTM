export interface NotebookCell {
  number: number;
  title: string;
  summary: string;
  code: string;
}

export const NOTEBOOK_CELLS: NotebookCell[] = [
  {
    number: 1,
    title: "Install Libraries & Import Dependencies",
    summary: "Installs the required Python packages once, imports deep learning and scientific libraries, fixes random seeds, and checks Google Colab GPU availability.",
    code: `# Install required libraries (run this once at the start of your Colab session)
!pip install -q tensorflow scikit-learn scipy matplotlib pandas numpy requests unlzw3

import os
import re
import gzip
import requests
import unlzw3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from datetime import datetime, timedelta
from scipy.ndimage import zoom
from scipy.stats import pearsonr
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, ConvLSTM2D, BatchNormalization, Conv2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Fix random seeds so results are repeatable every time you run the notebook
np.random.seed(42)
tf.random.set_seed(42)

# Check if Google Colab GPU is active
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow version:", tf.__version__)
print("GPU available:", gpus if gpus else "None (Running on CPU - consider enabling GPU in Runtime > Change runtime type)")`
  },
  {
    number: 2,
    title: "Configuration Block",
    summary: "Stores all tunable hyperparameters (GRID_SIZE, SEQ_LEN, EPOCHS, BATCH_SIZE, FILTERS) and the USE_SYNTHETIC_DATA switch in one place.",
    code: `# ==========================================
# CONFIGURATION BLOCK (Edit here if needed)
# ==========================================

# Set True to generate realistic synthetic data without needing NASA/CDDIS login.
# Set False to try downloading real CODE/IGS IONEX maps and NASA OMNIWeb data
# (it will automatically fall back to synthetic data if download/login fails).
USE_SYNTHETIC_DATA = True

# Spatial grid size (latitude_points, longitude_points)
# (36, 72) means 5-degree resolution. Reduce to (18, 36) if Colab runs out of RAM.
GRID_SIZE = (36, 72)

# Number of past hourly steps used to predict the next 1 hour TEC map
SEQ_LEN = 12

# Training settings (reduce EPOCHS, BATCH_SIZE, or FILTERS if memory is low)
EPOCHS = 25
BATCH_SIZE = 8
FILTERS = 32

# Date range: 30 days (720 hours) covering quiet days, a training storm,
# and a full test storm (including March 2015 St. Patrick's Day storm period)
START_DATE = "2015-02-25"
END_DATE   = "2015-03-27"   # Exclusive end date -> 30 full days = 720 hours

# Folder where all output plots, model checkpoints, and CSV tables will be saved
OUTPUT_DIR = "storm_tec_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Configuration loaded | Grid: {GRID_SIZE} | Seq Len: {SEQ_LEN} | Synthetic Mode: {USE_SYNTHETIC_DATA}")`
  },
  {
    number: 3,
    title: "Real IONEX & OMNIWeb Downloaders",
    summary: "Downloads and parses global CODE/IGS IONEX TEC maps into (time, lat, lon) arrays and fetches hourly Dst, Kp, IMF Bz, and solar wind speed from NASA OMNIWeb.",
    code: `# ==========================================
# REAL DATA DOWNLOADERS & PARSERS
# ==========================================

def parse_ionex_text(ionex_text, target_grid_size=GRID_SIZE):
    """
    Reads an IONEX text file and converts each hourly TEC map into a 2D numpy array.
    Returns:
      timestamps: list of pandas Timestamps (UTC)
      tec_maps: numpy array of shape (num_maps, H, W) in TECU
    """
    lines = ionex_text.splitlines()
    exponent = -1  # Standard IONEX multiplier is 10^-1 = 0.1 TECU

    for line in lines:
        if "EXPONENT" in line:
            try:
                exponent = int(line[:6].strip())
            except ValueError:
                exponent = -1
        if "END OF HEADER" in line:
            break

    scale_factor = 10.0 ** exponent
    timestamps = []
    maps_list = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if "START OF TEC MAP" in line:
            i += 1
            current_time = None
            lat_rows = []
            current_lat_vals = []

            while i < n_lines and "END OF TEC MAP" not in lines[i]:
                subline = lines[i]
                if "EPOCH OF CURRENT MAP" in subline:
                    parts = subline[:60].split()
                    yr, mo, dy, hr, mn, sc = map(int, parts[:6])
                    if hr == 24:
                        dt = datetime(yr, mo, dy, 0, mn, sc) + timedelta(days=1)
                    else:
                        dt = datetime(yr, mo, dy, hr, mn, sc)
                    current_time = pd.Timestamp(dt)

                elif "LAT/LON1/LON2/DLON/H" in subline:
                    if current_lat_vals:
                        lat_rows.append(current_lat_vals)
                        current_lat_vals = []
                else:
                    vals = []
                    for col in range(0, min(len(subline), 80), 5):
                        chunk = subline[col:col+5].strip()
                        if chunk:
                            try:
                                v = int(chunk)
                                vals.append(np.nan if v == 9999 else v * scale_factor)
                            except ValueError:
                                pass
                    current_lat_vals.extend(vals)
                i += 1

            if current_lat_vals:
                lat_rows.append(current_lat_vals)

            if current_time is not None and len(lat_rows) > 0:
                grid = np.array(lat_rows, dtype=np.float32)
                if np.isnan(grid).any():
                    grid = np.nan_to_num(grid, nan=np.nanmean(grid))
                zoom_factors = (target_grid_size[0] / grid.shape[0], target_grid_size[1] / grid.shape[1])
                resized_grid = zoom(grid, zoom_factors, order=1)
                timestamps.append(current_time)
                maps_list.append(resized_grid)
        i += 1

    return timestamps, np.array(maps_list, dtype=np.float32)


def download_real_ionex_range(start_date, end_date, target_grid_size=GRID_SIZE):
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    all_times = []
    all_maps = []

    current_dt = start_dt
    while current_dt < end_dt:
        year = current_dt.year
        yy = str(year)[-2:]
        doy = current_dt.timetuple().tm_yday
        url = f"http://ftp.aiub.unibe.ch/CODE/{year}/CODG{doy:03d}0.{yy}I.Z"
        print(f"Downloading IONEX: {url}")
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()

        raw_bytes = resp.content
        if url.endswith(".Z"):
            text = unlzw3.unlzw(raw_bytes).decode("utf-8", errors="ignore")
        elif url.endswith(".gz"):
            text = gzip.decompress(raw_bytes).decode("utf-8", errors="ignore")
        else:
            text = raw_bytes.decode("utf-8", errors="ignore")

        ts, maps = parse_ionex_text(text, target_grid_size=target_grid_size)
        all_times.extend(ts)
        all_maps.append(maps)
        current_dt += timedelta(days=1)

    combined_maps = np.concatenate(all_maps, axis=0)
    return all_times, combined_maps


def download_real_omniweb(start_date, end_date):
    s_dt = pd.to_datetime(start_date)
    e_dt = pd.to_datetime(end_date) - timedelta(hours=1)

    url = "https://omniweb.gsfc.nasa.gov/cgi/nx1.cgi"
    params = {
        "activity": "retrieve",
        "res": "hour",
        "spacecraft": "omni2",
        "start_date": s_dt.strftime("%Y%m%d"),
        "end_date": e_dt.strftime("%Y%m%d"),
        "vars": ["16", "24", "38", "40"],
        "scale": "Linear",
        "view": "0",
        "ns": "1"
    }
    print("Querying NASA OMNIWeb for hourly Dst, Kp, IMF Bz, and Solar Wind Speed...")
    resp = requests.post(url, data=params, timeout=30)
    resp.raise_for_status()

    rows = []
    pattern = re.compile(r"^\\s*(\\d{4})\\s+(\\d{1,3})\\s+(\\d{1,2})\\s+([-\\d.]+)\\s+([-\\d.]+)\\s+([-\\d.]+)\\s+([-\\d.]+)")
    for line in resp.text.splitlines():
        m = pattern.match(line)
        if m:
            yr, doy, hr = int(m.group(1)), int(m.group(2)), int(m.group(3))
            bz = float(m.group(4))
            speed = float(m.group(5))
            kp = float(m.group(6)) / 10.0
            dst = float(m.group(7))
            ts = pd.Timestamp(datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hr))
            rows.append([ts, dst, kp, bz, speed])

    if not rows:
        raise ValueError("No OMNIWeb rows parsed from response.")

    df = pd.DataFrame(rows, columns=["timestamp", "Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"])
    df.loc[df["IMF_Bz"] > 900, "IMF_Bz"] = np.nan
    df.loc[df["Solar_Wind_Speed"] > 9000, "Solar_Wind_Speed"] = np.nan
    df.loc[df["Kp"] > 9.5, "Kp"] = np.nan
    df.loc[df["Dst"] > 9000, "Dst"] = np.nan
    df = df.set_index("timestamp").interpolate(method="time").bfill().ffill().reset_index()
    return df`
  },
  {
    number: 4,
    title: "Synthetic Generator & Hourly Data Alignment",
    summary: "Generates realistic global TEC maps and storm parameters if USE_SYNTHETIC_DATA is True or download fails, and aligns all inputs on hourly UTC timestamps.",
    code: `# ==========================================
# SYNTHETIC DATA GENERATOR & DATA ALIGNMENT
# ==========================================

def generate_synthetic_dataset(start_date, end_date, grid_size=GRID_SIZE):
    """
    Generates physically realistic hourly TEC maps and storm parameters:
      - Two full geomagnetic storms (Storm 1 for training, Storm 2 for testing)
      - Quiet baseline + Initial phase (SSC) + Main phase (deep Dst drop) + Recovery phase
      - TEC maps include daily solar rotation, Equatorial Ionization Anomaly,
        storm-time enhancements, and mid-latitude depletions.
    """
    timestamps = pd.date_range(start=start_date, end=end_date, freq="1h", inclusive="left")
    T = len(timestamps)
    H, W = grid_size

    dst = np.full(T, -6.0, dtype=np.float32) + np.random.normal(0, 2.5, size=T).astype(np.float32)
    bz = np.random.normal(0.5, 1.4, size=T).astype(np.float32)
    speed = 360.0 + np.random.normal(0, 15.0, size=T).astype(np.float32)
    kp = np.clip(1.3 + np.random.normal(0, 0.35, size=T), 0.0, 9.0).astype(np.float32)

    def add_geomagnetic_storm(start_hr, peak_ssc, min_dst, main_dur=12, rec_tau=26.0):
        ssc_len = 6
        for k in range(ssc_len):
            idx = start_hr + k
            if 0 <= idx < T:
                frac = np.sin(np.pi * (k + 1) / (ssc_len + 1))
                dst[idx] += peak_ssc * frac + 8.0
                speed[idx] += 220.0 * (k + 1) / ssc_len
                bz[idx] += 4.0 * frac
                kp[idx] = np.clip(kp[idx] + 2.5, 0, 9)

        main_start = start_hr + ssc_len
        for k in range(main_dur):
            idx = main_start + k
            if 0 <= idx < T:
                progress = (k + 1) / main_dur
                dst[idx] = min_dst * (progress ** 1.15) + np.random.normal(0, 3.0)
                bz[idx] = -18.0 * np.sin(np.pi * progress) - 4.0 + np.random.normal(0, 1.2)
                speed[idx] = 630.0 + 90.0 * progress + np.random.normal(0, 15.0)
                kp[idx] = np.clip(4.5 + 3.8 * progress + np.random.normal(0, 0.3), 0, 9)

        rec_start = main_start + main_dur
        for k in range(110):
            idx = rec_start + k
            if 0 <= idx < T:
                decay = np.exp(-k / rec_tau)
                dst[idx] = min_dst * decay - 8.0 * (1.0 - decay) + np.random.normal(0, 2.5)
                bz[idx] = -3.0 * decay + np.random.normal(0, 1.2)
                speed[idx] = 370.0 + 280.0 * decay + np.random.normal(0, 12.0)
                kp[idx] = np.clip(1.5 + 4.5 * decay + np.random.normal(0, 0.3), 0, 9)

    add_geomagnetic_storm(start_hr=180, peak_ssc=22.0, min_dst=-135.0, main_dur=11, rec_tau=22.0)
    add_geomagnetic_storm(start_hr=455, peak_ssc=12.0, min_dst=-68.0, main_dur=8, rec_tau=14.0)
    add_geomagnetic_storm(start_hr=570, peak_ssc=26.0, min_dst=-215.0, main_dur=13, rec_tau=28.0)

    omni_df = pd.DataFrame({
        "timestamp": timestamps,
        "Dst": np.round(dst, 2),
        "Kp": np.round(np.clip(kp, 0.0, 9.0), 2),
        "IMF_Bz": np.round(bz, 2),
        "Solar_Wind_Speed": np.round(np.clip(speed, 250.0, 950.0), 2)
    })

    lats = np.linspace(87.5, -87.5, H, dtype=np.float32)
    lons = np.linspace(-180.0, 175.0, W, dtype=np.float32)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    eia_north = np.exp(-((lat_grid - 15.0) ** 2) / (2 * 13.0 ** 2))
    eia_south = np.exp(-((lat_grid + 15.0) ** 2) / (2 * 13.0 ** 2))
    equatorial_base = np.exp(-(lat_grid ** 2) / (2 * 28.0 ** 2))
    lat_structure = 8.0 + 26.0 * (0.65 * eia_north + 0.60 * eia_south + 0.35 * equatorial_base)

    auroral_mask = np.exp(-((np.abs(lat_grid) - 66.0) ** 2) / (2 * 6.0 ** 2))
    midlat_mask = np.exp(-((np.abs(lat_grid) - 42.0) ** 2) / (2 * 14.0 ** 2))

    tec_maps = np.zeros((T, H, W), dtype=np.float32)
    dst_smooth = pd.Series(dst).rolling(window=5, min_periods=1, center=False).mean().values
    dst_rate = np.gradient(dst_smooth)

    for idx, ts in enumerate(timestamps):
        utc_hour = ts.hour + ts.minute / 60.0
        subsolar_lon = (12.0 - utc_hour) * 15.0
        local_angle = np.deg2rad(lon_grid - subsolar_lon)

        diurnal = 0.42 + 0.58 * np.maximum(0.0, np.cos(local_angle - np.deg2rad(30.0)))
        quiet_tec = lat_structure * diurnal

        pos_trigger = max(0.0, -bz[idx] / 20.0) * (1.0 if dst_rate[idx] < -1.0 else 0.4)
        if dst[idx] > 10.0:
            pos_trigger += 0.25
        positive_storm = 14.0 * pos_trigger * (0.7 * eia_north + 0.7 * eia_south) * diurnal

        neg_strength = max(0.0, (-dst_smooth[idx] - 40.0) / 160.0)
        negative_storm = -11.0 * neg_strength * midlat_mask * (0.5 + 0.5 * diurnal)

        auroral_boost = 10.0 * (kp[idx] / 9.0) * auroral_mask

        noise = np.random.normal(0.0, 0.7, size=(H, W)).astype(np.float32)
        map_t = quiet_tec + positive_storm + negative_storm + auroral_boost + noise
        tec_maps[idx] = np.clip(map_t, 1.5, 110.0)

    return timestamps, tec_maps, omni_df


def load_and_align_data():
    if not USE_SYNTHETIC_DATA:
        try:
            tec_times, raw_tec = download_real_ionex_range(START_DATE, END_DATE, GRID_SIZE)
            omni_df = download_real_omniweb(START_DATE, END_DATE)

            tec_index_df = pd.DataFrame({"timestamp": pd.to_datetime(tec_times), "tec_idx": np.arange(len(tec_times))})
            tec_index_df = tec_index_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

            merged = pd.merge(tec_index_df, omni_df, on="timestamp", how="inner").sort_values("timestamp")
            if len(merged) < SEQ_LEN + 20:
                raise ValueError("Aligned real dataset has too few overlapping hours.")

            aligned_tec = raw_tec[merged["tec_idx"].values]
            aligned_omni = merged[["timestamp", "Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"]].reset_index(drop=True)
            print("Successfully loaded and aligned REAL IONEX + OMNIWeb data!")
            return aligned_tec, aligned_omni
        except Exception as exc:
            print(f"[Fallback Triggered] Real download failed or required login: {exc}")
            print("Switching to realistic synthetic data so the full pipeline runs smoothly...")

    _, tec_maps, omni_df = generate_synthetic_dataset(START_DATE, END_DATE, GRID_SIZE)
    print("Generated and aligned realistic SYNTHETIC TEC + Storm Parameter dataset!")
    return tec_maps, omni_df


tec_maps, omni_df = load_and_align_data()

print("\\n--- Dataset Summary ---")
print(f"TEC array shape (time, lat, lon): {tec_maps.shape}")
print(f"Storm DataFrame shape:            {omni_df.shape}")
print(f"Time range: {omni_df['timestamp'].iloc[0]}  to  {omni_df['timestamp'].iloc[-1]}")
print(omni_df.head(5))`
  },
  {
    number: 5,
    title: "Storm Phase Identification (Dst Index)",
    summary: "Labels every hour into Quiet, Initial, Main, or Recovery storm phases using Dst rules and plots Dst shaded by phase.",
    code: `# ==========================================
# PART B: STORM PHASE IDENTIFICATION (Dst)
# ==========================================

def identify_storm_phases(dst_series):
    """
    Labels every hourly step into Quiet, Initial, Main, or Recovery phase using Dst.

    Physical Rules Used:
      1. Quiet:    Dst > -30 nT with no storm onset or recovery trend.
      2. Initial:  Dst rises slightly above normal (Sudden Storm Commencement / SSC)
                   just before the large main-phase drop.
      3. Main:     Dst drops sharply into negative values and reaches below -50 nT
                   down to the storm minimum (Dst_min).
      4. Recovery: After Dst_min, Dst rises gradually back toward 0 nT until it
                   stabilizes back in the quiet range (Dst > -30 nT).
    """
    dst = np.asarray(dst_series, dtype=np.float32)
    T = len(dst)
    phases = np.array(["Quiet"] * T, dtype=object)

    dst_smooth = pd.Series(dst).rolling(window=3, center=True, min_periods=1).mean().values

    below_50 = dst_smooth <= -50.0
    storm_windows = []
    i = 0
    while i < T:
        if below_50[i]:
            start = i
            while i < T and below_50[i]:
                i += 1
            end = i - 1
            if storm_windows and (start - storm_windows[-1][1] <= 24):
                storm_windows[-1] = (storm_windows[-1][0], end)
            else:
                storm_windows.append((start, end))
        else:
            i += 1

    for core_start, core_end in storm_windows:
        t_min = core_start + int(np.argmin(dst_smooth[core_start:core_end + 1]))

        main_start = core_start
        while main_start > 0 and dst_smooth[main_start - 1] > dst_smooth[main_start] and dst_smooth[main_start] < 0.0:
            main_start -= 1
            if core_start - main_start > 15:
                break
        phases[main_start:t_min + 1] = "Main"

        init_end = main_start
        init_start = init_end
        while init_start > 0 and (init_end - init_start) < 12:
            if dst[init_start - 1] > 2.0 or dst_smooth[init_start - 1] > 0.0:
                init_start -= 1
            else:
                break
        if init_start < init_end:
            phases[init_start:init_end] = "Initial"

        rec_idx = t_min + 1
        while rec_idx < T:
            if dst_smooth[rec_idx] > -30.0:
                lookahead = dst_smooth[rec_idx:min(T, rec_idx + 3)]
                if np.all(lookahead > -30.0):
                    break
            phases[rec_idx] = "Recovery"
            rec_idx += 1

    return phases


omni_df["Phase"] = identify_storm_phases(omni_df["Dst"].values)

print("Storm phase counts across the full dataset (hours):")
print(omni_df["Phase"].value_counts())

phase_colors = {
    "Quiet": "#b8e994",
    "Initial": "#f6e58d",
    "Main": "#ff7979",
    "Recovery": "#7ed6df"
}

fig, ax = plt.subplots(figsize=(14, 5))
timestamps = omni_df["timestamp"].values
dst_vals = omni_df["Dst"].values
phases_arr = omni_df["Phase"].values

start_idx = 0
shown_labels = set()
for idx in range(1, len(phases_arr) + 1):
    if idx == len(phases_arr) or phases_arr[idx] != phases_arr[start_idx]:
        ph = phases_arr[start_idx]
        lbl = ph if ph not in shown_labels else None
        shown_labels.add(ph)
        ax.axvspan(timestamps[start_idx], timestamps[idx - 1],
                   color=phase_colors[ph], alpha=0.45, label=lbl)
        start_idx = idx

ax.plot(timestamps, dst_vals, color="#1e272e", linewidth=1.4, label="Dst Index (nT)")
ax.axhline(-30, color="gray", linestyle="--", linewidth=0.9, label="Quiet threshold (-30 nT)")
ax.axhline(-50, color="darkred", linestyle=":", linewidth=1.0, label="Storm threshold (-50 nT)")

ax.set_title("Geomagnetic Storm Phase Identification using Dst Index", fontsize=13, fontweight="bold")
ax.set_xlabel("Time (UTC)")
ax.set_ylabel("Dst (nT)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.grid(True, alpha=0.3)
ax.legend(loc="lower left", ncol=4, fontsize=9)
plt.tight_layout()

phase_plot_path = os.path.join(OUTPUT_DIR, "fig0_dst_storm_phases.png")
plt.savefig(phase_plot_path, dpi=150)
plt.show()
print(f"Saved Dst phase plot to: {phase_plot_path}")`
  },
  {
    number: 6,
    title: "Preprocessing, Channel Broadcasting & Sequence Split",
    summary: "Normalizes TEC and storm drivers without leakage, broadcasts storm parameters across lat-lon grids, builds 12-hour sequences, and splits chronologically.",
    code: `# ==========================================
# PART C: PREPROCESSING & SEQUENCE CREATION
# ==========================================

T, H, W = tec_maps.shape
param_cols = ["Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"]

train_end = int(0.60 * T)
val_end   = int(0.73 * T)

print(f"Time split indices -> Train: 0:{train_end} | Val: {train_end}:{val_end} | Test: {val_end}:{T}")

tec_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
tec_scaler.fit(tec_maps[:train_end].reshape(-1, 1))
tec_scaled = tec_scaler.transform(tec_maps.reshape(-1, 1)).reshape(T, H, W).astype(np.float32)

param_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
param_scaler.fit(omni_df[param_cols].iloc[:train_end].values)
params_scaled = param_scaler.transform(omni_df[param_cols].values).astype(np.float32)

params_grid = np.broadcast_to(params_scaled[:, None, None, :], (T, H, W, len(param_cols)))
full_grid = np.concatenate([tec_scaled[..., None], params_grid], axis=-1)


def build_sequences(grid_data, tec_target, phases, timestamps, start_i, end_i, seq_len=SEQ_LEN):
    X_list, y_list, phase_list, time_list = [], [], [], []
    for t in range(start_i + seq_len, end_i):
        X_list.append(grid_data[t - seq_len:t])
        y_list.append(tec_target[t, ..., None])
        phase_list.append(phases[t])
        time_list.append(timestamps[t])
    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(phase_list, dtype=object),
        np.array(time_list)
    )


phases_all = omni_df["Phase"].values
times_all  = omni_df["timestamp"].values

X_train, y_train, phase_train, time_train = build_sequences(full_grid, tec_scaled, phases_all, times_all, 0, train_end)
X_val,   y_val,   phase_val,   time_val   = build_sequences(full_grid, tec_scaled, phases_all, times_all, train_end, val_end)
X_test,  y_test,  phase_test,  time_test  = build_sequences(full_grid, tec_scaled, phases_all, times_all, val_end, T)

print("\\n--- Sequence Shapes ---")
print(f"X_train: {X_train.shape} | y_train: {y_train.shape}")
print(f"X_val:   {X_val.shape}   | y_val:   {y_val.shape}")
print(f"X_test:  {X_test.shape}  | y_test:  {y_test.shape}")
print("\\nTest set phase distribution (samples):")
print(pd.Series(phase_test).value_counts())`
  },
  {
    number: 7,
    title: "Build ConvLSTM2D Encoder Model",
    summary: "Constructs the 3-layer ConvLSTM2D + BatchNormalization encoder model ending in a 1-filter Conv2D output map and prints model.summary().",
    code: `# ==========================================
# PART D: CONVLSTM2D MODEL ARCHITECTURE
# ==========================================

def build_convlstm_model(seq_len, height, width, num_channels, filters=FILTERS):
    inputs = Input(shape=(seq_len, height, width, num_channels), name="input_sequence")

    x = ConvLSTM2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        return_sequences=True,
        activation="tanh",
        name="convlstm_1"
    )(inputs)
    x = BatchNormalization(name="bn_1")(x)

    x = ConvLSTM2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        return_sequences=True,
        activation="tanh",
        name="convlstm_2"
    )(x)
    x = BatchNormalization(name="bn_2")(x)

    x = ConvLSTM2D(
        filters=max(8, filters // 2),
        kernel_size=(3, 3),
        padding="same",
        return_sequences=False,
        activation="tanh",
        name="convlstm_3"
    )(x)
    x = BatchNormalization(name="bn_3")(x)

    outputs = Conv2D(
        filters=1,
        kernel_size=(3, 3),
        padding="same",
        activation="linear",
        name="tec_output_map"
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="Storm_TEC_ConvLSTM")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]
    )
    return model


num_channels = X_train.shape[-1]
model = build_convlstm_model(SEQ_LEN, H, W, num_channels, filters=FILTERS)
model.summary()`
  },
  {
    number: 8,
    title: "Train Model with Callbacks",
    summary: "Trains the ConvLSTM model using EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau callbacks.",
    code: `# ==========================================
# MODEL TRAINING WITH CALLBACKS
# ==========================================

checkpoint_path = os.path.join(OUTPUT_DIR, "best_convlstm_tec.keras")

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1
    )
]

print("Starting ConvLSTM training...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)

print(f"\\nTraining complete! Best model saved at: {checkpoint_path}")`
  },
  {
    number: 9,
    title: "Evaluation & Persistence Baseline Comparison",
    summary: "Predicts test TEC maps, restores physical TECU scale, compares ConvLSTM against Persistence overall and per storm phase, and saves evaluation_metrics.csv.",
    code: `# ==========================================
# PART E: EVALUATION & PERSISTENCE BASELINE
# ==========================================

y_pred_scaled = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
y_pers_scaled = X_test[:, -1, :, :, 0:1]

n_test = len(y_test)
y_true_tecu = tec_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(n_test, H, W)
y_pred_tecu = tec_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(n_test, H, W)
y_pers_tecu = tec_scaler.inverse_transform(y_pers_scaled.reshape(-1, 1)).reshape(n_test, H, W)


def compute_metrics(y_true, y_pred):
    yt = y_true.ravel()
    yp = y_pred.ravel()
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae  = float(mean_absolute_error(yt, yp))
    r, _ = pearsonr(yt, yp)
    return rmse, mae, float(r)


eval_rows = []
segments = ["Overall", "Quiet", "Initial", "Main", "Recovery"]

for seg in segments:
    mask = np.ones(n_test, dtype=bool) if seg == "Overall" else (phase_test == seg)
    sample_count = int(np.sum(mask))
    if sample_count == 0:
        continue

    c_rmse, c_mae, c_r = compute_metrics(y_true_tecu[mask], y_pred_tecu[mask])
    p_rmse, p_mae, p_r = compute_metrics(y_true_tecu[mask], y_pers_tecu[mask])

    eval_rows.append({
        "Phase": seg,
        "Samples": sample_count,
        "ConvLSTM_RMSE": round(c_rmse, 4),
        "Persistence_RMSE": round(p_rmse, 4),
        "ConvLSTM_MAE": round(c_mae, 4),
        "Persistence_MAE": round(p_mae, 4),
        "ConvLSTM_Pearson_r": round(c_r, 4),
        "Persistence_Pearson_r": round(p_r, 4),
    })

metrics_df = pd.DataFrame(eval_rows)
csv_path = os.path.join(OUTPUT_DIR, "evaluation_metrics.csv")
metrics_df.to_csv(csv_path, index=False)

print("\\n=== Test Set Evaluation: ConvLSTM vs Persistence Baseline (TECU) ===")
print(metrics_df.to_string(index=False))
print(f"\\nSaved evaluation table to: {csv_path}")`
  },
  {
    number: 10,
    title: "Visualizations 1 & 2: Loss Curves & Phase TEC Maps",
    summary: "Plots training/validation loss curves and side-by-side Actual vs Predicted vs Difference TEC maps for each storm phase.",
    code: `# ==========================================
# PART F (1 & 2): LOSS CURVES & PHASE TEC MAPS
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(history.history["loss"], label="Train Loss (MSE)", linewidth=2)
axes[0].plot(history.history["val_loss"], label="Validation Loss (MSE)", linewidth=2)
axes[0].set_title("Training & Validation MSE Loss", fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE (Normalized)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["mae"], label="Train MAE", linewidth=2)
axes[1].plot(history.history["val_mae"], label="Validation MAE", linewidth=2)
axes[1].set_title("Training & Validation MAE", fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MAE (Normalized)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
loss_fig_path = os.path.join(OUTPUT_DIR, "fig1_loss_curves.png")
plt.savefig(loss_fig_path, dpi=150)
plt.show()
print(f"Saved: {loss_fig_path}")

phase_order = [p for p in ["Quiet", "Initial", "Main", "Recovery"] if np.any(phase_test == p)]
n_rows = len(phase_order)

fig, axes = plt.subplots(n_rows, 3, figsize=(15, 3.6 * n_rows))
if n_rows == 1:
    axes = np.expand_dims(axes, axis=0)

vmin_tec = float(np.percentile(y_true_tecu, 1))
vmax_tec = float(np.percentile(y_true_tecu, 99))

for row_idx, ph in enumerate(phase_order):
    ph_indices = np.where(phase_test == ph)[0]
    sample_idx = ph_indices[len(ph_indices) // 2]
    sample_ts = pd.Timestamp(time_test[sample_idx]).strftime("%Y-%m-%d %H:%M UTC")

    actual_map = y_true_tecu[sample_idx]
    pred_map   = y_pred_tecu[sample_idx]
    diff_map   = pred_map - actual_map

    im0 = axes[row_idx, 0].imshow(
        actual_map, cmap="jet", extent=[-180, 180, -90, 90],
        aspect="auto", vmin=vmin_tec, vmax=vmax_tec
    )
    axes[row_idx, 0].set_title(f"{ph} Phase - Actual TEC\\n({sample_ts})", fontsize=10, fontweight="bold")
    axes[row_idx, 0].set_ylabel("Latitude (deg)")
    plt.colorbar(im0, ax=axes[row_idx, 0], fraction=0.046, pad=0.04, label="TECU")

    im1 = axes[row_idx, 1].imshow(
        pred_map, cmap="jet", extent=[-180, 180, -90, 90],
        aspect="auto", vmin=vmin_tec, vmax=vmax_tec
    )
    axes[row_idx, 1].set_title(f"{ph} Phase - Predicted TEC\\n(ConvLSTM)", fontsize=10, fontweight="bold")
    plt.colorbar(im1, ax=axes[row_idx, 1], fraction=0.046, pad=0.04, label="TECU")

    diff_lim = max(3.0, float(np.percentile(np.abs(diff_map), 98)))
    im2 = axes[row_idx, 2].imshow(
        diff_map, cmap="RdBu_r", extent=[-180, 180, -90, 90],
        aspect="auto", vmin=-diff_lim, vmax=diff_lim
    )
    axes[row_idx, 2].set_title(f"{ph} Phase - Error (Pred - Actual)\\nRMSE: {np.sqrt(np.mean(diff_map**2)):.2f} TECU",
                               fontsize=10, fontweight="bold")
    plt.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046, pad=0.04, label="Delta TECU")

    for col in range(3):
        axes[row_idx, col].set_xlabel("Longitude (deg)")

plt.tight_layout()
maps_fig_path = os.path.join(OUTPUT_DIR, "fig2_phase_tec_maps.png")
plt.savefig(maps_fig_path, dpi=150)
plt.show()
print(f"Saved: {maps_fig_path}")`
  },
  {
    number: 11,
    title: "Visualizations 3, 4 & 5: Time Series, Scatter & Phase Bars",
    summary: "Generates the shaded single-location TEC time series, Predicted vs Actual scatter plot with Pearson r, and phase-wise bar charts.",
    code: `# ==========================================
# PART F (3, 4 & 5): TIME SERIES, SCATTER & BAR CHARTS
# ==========================================

lats_grid = np.linspace(87.5, -87.5, H)
lons_grid = np.linspace(-180.0, 175.0, W)
lat_idx = int(np.argmin(np.abs(lats_grid - 15.0)))
lon_idx = int(np.argmin(np.abs(lons_grid - 75.0)))
chosen_lat = lats_grid[lat_idx]
chosen_lon = lons_grid[lon_idx]

actual_series = y_true_tecu[:, lat_idx, lon_idx]
pred_series   = y_pred_tecu[:, lat_idx, lon_idx]
pers_series   = y_pers_tecu[:, lat_idx, lon_idx]
test_ts       = pd.to_datetime(time_test)

fig, ax = plt.subplots(figsize=(14, 5))

start_i = 0
shown = set()
for idx in range(1, len(phase_test) + 1):
    if idx == len(phase_test) or phase_test[idx] != phase_test[start_i]:
        ph = phase_test[start_i]
        lbl = f"{ph} Phase" if ph not in shown else None
        shown.add(ph)
        ax.axvspan(test_ts[start_i], test_ts[idx - 1],
                   color=phase_colors.get(ph, "#dfe6e9"), alpha=0.40, label=lbl)
        start_i = idx

ax.plot(test_ts, actual_series, color="#1e272e", linewidth=2.0, label="Actual TEC")
ax.plot(test_ts, pred_series, color="#e84118", linestyle="--", linewidth=1.8, label="ConvLSTM Predicted TEC")
ax.plot(test_ts, pers_series, color="#7f8fa6", linestyle=":", linewidth=1.3, alpha=0.85, label="Persistence Baseline")

ax.set_title(f"TEC Time Series at Location ({chosen_lat:.1f}°N, {chosen_lon:.1f}°E) During Test Storm",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Time (UTC)")
ax.set_ylabel("TEC (TECU)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
plt.xticks(rotation=20)
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", ncol=3, fontsize=9)
plt.tight_layout()

ts_fig_path = os.path.join(OUTPUT_DIR, "fig3_tec_timeseries.png")
plt.savefig(ts_fig_path, dpi=150)
plt.show()
print(f"Saved: {ts_fig_path}")

yt_flat = y_true_tecu.ravel()
yp_flat = y_pred_tecu.ravel()
overall_r, _ = pearsonr(yt_flat, yp_flat)

max_pts = 15000
if len(yt_flat) > max_pts:
    rng = np.random.default_rng(42)
    sel = rng.choice(len(yt_flat), size=max_pts, replace=False)
    yt_plot, yp_plot = yt_flat[sel], yp_flat[sel]
else:
    yt_plot, yp_plot = yt_flat, yp_flat

fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.scatter(yt_plot, yp_plot, s=8, alpha=0.30, color="#0984e3", edgecolors="none", label="Test Grid Points")

min_val = min(yt_plot.min(), yp_plot.min())
max_val = max(yt_plot.max(), yp_plot.max())
ax.plot([min_val, max_val], [min_val, max_val], color="#d63031", linestyle="--", linewidth=2, label="Ideal Fit (y = x)")

ax.set_title(f"Predicted vs Actual TEC (Test Set)\\nPearson Correlation r = {overall_r:.4f}",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Actual TEC (TECU)")
ax.set_ylabel("Predicted TEC (TECU)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()

scatter_fig_path = os.path.join(OUTPUT_DIR, "fig4_scatter_correlation.png")
plt.savefig(scatter_fig_path, dpi=150)
plt.show()
print(f"Saved: {scatter_fig_path}")

phase_df = metrics_df[metrics_df["Phase"] != "Overall"].copy()
x_pos = np.arange(len(phase_df))
bar_w = 0.35

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

axes[0].bar(x_pos - bar_w / 2, phase_df["ConvLSTM_RMSE"], width=bar_w, color="#0984e3", label="ConvLSTM")
axes[0].bar(x_pos + bar_w / 2, phase_df["Persistence_RMSE"], width=bar_w, color="#b2bec3", label="Persistence")
axes[0].set_title("RMSE per Storm Phase (Lower is Better)", fontweight="bold")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(phase_df["Phase"])
axes[0].set_ylabel("RMSE (TECU)")
axes[0].legend()
axes[0].grid(True, axis="y", alpha=0.3)

axes[1].bar(x_pos - bar_w / 2, phase_df["ConvLSTM_MAE"], width=bar_w, color="#00b894", label="ConvLSTM")
axes[1].bar(x_pos + bar_w / 2, phase_df["Persistence_MAE"], width=bar_w, color="#b2bec3", label="Persistence")
axes[1].set_title("MAE per Storm Phase (Lower is Better)", fontweight="bold")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(phase_df["Phase"])
axes[1].set_ylabel("MAE (TECU)")
axes[1].legend()
axes[1].grid(True, axis="y", alpha=0.3)

axes[2].bar(x_pos - bar_w / 2, phase_df["ConvLSTM_Pearson_r"], width=bar_w, color="#6c5ce7", label="ConvLSTM")
axes[2].bar(x_pos + bar_w / 2, phase_df["Persistence_Pearson_r"], width=bar_w, color="#b2bec3", label="Persistence")
axes[2].set_title("Pearson r per Storm Phase (Higher is Better)", fontweight="bold")
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(phase_df["Phase"])
axes[2].set_ylabel("Pearson r")
axes[2].set_ylim(max(0.0, float(phase_df[["ConvLSTM_Pearson_r", "Persistence_Pearson_r"]].min().min()) - 0.1), 1.02)
axes[2].legend()
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
bar_fig_path = os.path.join(OUTPUT_DIR, "fig5_phase_metrics_bar.png")
plt.savefig(bar_fig_path, dpi=150)
plt.show()
print(f"Saved: {bar_fig_path}")`
  },
  {
    number: 12,
    title: "Output Summary & Colab Download Helper",
    summary: "Lists all saved figures, evaluation CSV, and model checkpoint inside storm_tec_outputs/ with an optional Colab ZIP download snippet.",
    code: `# ==========================================
# OUTPUT SUMMARY & DOWNLOAD HELPER
# ==========================================

print(f"All files saved inside '{OUTPUT_DIR}/':")
for fname in sorted(os.listdir(OUTPUT_DIR)):
    fpath = os.path.join(OUTPUT_DIR, fname)
    size_kb = os.path.getsize(fpath) / 1024.0
    print(f"  - {fname} ({size_kb:.1f} KB)")

# Optional: Uncomment the lines below if you want Colab to zip and download all outputs
# import shutil
# from google.colab import files
# shutil.make_archive("storm_tec_results", "zip", OUTPUT_DIR)
# files.download("storm_tec_results.zip")`
  }
];
