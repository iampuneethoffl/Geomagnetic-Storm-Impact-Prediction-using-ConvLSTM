"""
Geomagnetic Storm Impact Prediction using ConvLSTM
Standalone Python script matching the 12-cell Google Colab notebook.
"""

import os
import re
import gzip
import requests
import unlzw3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend for Streamlit/server deployment.

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.ioff()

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

# ==========================================
# CONFIGURATION BLOCK
# ==========================================
USE_SYNTHETIC_DATA = True
GRID_SIZE = (36, 72)
SEQ_LEN = 12
EPOCHS = 25
BATCH_SIZE = 8
FILTERS = 32
START_DATE = "2015-02-25"
END_DATE = "2015-03-27"
OUTPUT_DIR = "storm_tec_outputs"


def parse_ionex_text(ionex_text, target_grid_size=GRID_SIZE):
    lines = ionex_text.splitlines()
    exponent = -1
    for line in lines:
        if "EXPONENT" in line:
            try:
                exponent = int(line[:6].strip())
            except ValueError:
                exponent = -1
        if "END OF HEADER" in line:
            break

    scale_factor = 10.0 ** exponent
    timestamps, maps_list = [], []
    i, n_lines = 0, len(lines)

    while i < n_lines:
        if "START OF TEC MAP" in lines[i]:
            i += 1
            current_time = None
            lat_rows, current_lat_vals = [], []
            while i < n_lines and "END OF TEC MAP" not in lines[i]:
                subline = lines[i]
                if "EPOCH OF CURRENT MAP" in subline:
                    yr, mo, dy, hr, mn, sc = map(int, subline[:60].split()[:6])
                    dt = datetime(yr, mo, dy, 0, mn, sc) + timedelta(days=1) if hr == 24 else datetime(yr, mo, dy, hr, mn, sc)
                    current_time = pd.Timestamp(dt)
                elif "LAT/LON1/LON2/DLON/H" in subline:
                    if current_lat_vals:
                        lat_rows.append(current_lat_vals)
                        current_lat_vals = []
                else:
                    vals = []
                    for col in range(0, min(len(subline), 80), 5):
                        chunk = subline[col:col + 5].strip()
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

            if current_time is not None and lat_rows:
                grid = np.array(lat_rows, dtype=np.float32)
                if np.isnan(grid).any():
                    grid = np.nan_to_num(grid, nan=np.nanmean(grid))
                zoom_factors = (target_grid_size[0] / grid.shape[0], target_grid_size[1] / grid.shape[1])
                timestamps.append(current_time)
                maps_list.append(zoom(grid, zoom_factors, order=1))
        i += 1
    return timestamps, np.array(maps_list, dtype=np.float32)


def download_real_ionex_range(start_date, end_date, target_grid_size=GRID_SIZE):
    start_dt, end_dt = pd.to_datetime(start_date), pd.to_datetime(end_date)
    all_times, all_maps = [], []
    current_dt = start_dt
    while current_dt < end_dt:
        year = current_dt.year
        yy = str(year)[-2:]
        doy = current_dt.timetuple().tm_yday
        url = f"http://ftp.aiub.unibe.ch/CODE/{year}/CODG{doy:03d}0.{yy}I.Z"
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
    return all_times, np.concatenate(all_maps, axis=0)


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
        "ns": "1",
    }
    resp = requests.post(url, data=params, timeout=30)
    resp.raise_for_status()
    rows = []
    pattern = re.compile(r"^\s*(\d{4})\s+(\d{1,3})\s+(\d{1,2})\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)")
    for line in resp.text.splitlines():
        m = pattern.match(line)
        if m:
            yr, doy, hr = int(m.group(1)), int(m.group(2)), int(m.group(3))
            bz, speed, kp, dst = float(m.group(4)), float(m.group(5)), float(m.group(6)) / 10.0, float(m.group(7))
            ts = pd.Timestamp(datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hr))
            rows.append([ts, dst, kp, bz, speed])
    if not rows:
        raise ValueError("No OMNIWeb rows parsed from response.")
    df = pd.DataFrame(rows, columns=["timestamp", "Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"])
    df.loc[df["IMF_Bz"] > 900, "IMF_Bz"] = np.nan
    df.loc[df["Solar_Wind_Speed"] > 9000, "Solar_Wind_Speed"] = np.nan
    df.loc[df["Kp"] > 9.5, "Kp"] = np.nan
    df.loc[df["Dst"] > 9000, "Dst"] = np.nan
    return df.set_index("timestamp").interpolate(method="time").bfill().ffill().reset_index()


def generate_synthetic_dataset(start_date, end_date, grid_size=GRID_SIZE):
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

    add_geomagnetic_storm(180, 22.0, -135.0, main_dur=11, rec_tau=22.0)
    add_geomagnetic_storm(455, 12.0, -68.0, main_dur=8, rec_tau=14.0)
    add_geomagnetic_storm(570, 26.0, -215.0, main_dur=13, rec_tau=28.0)

    omni_df = pd.DataFrame({
        "timestamp": timestamps,
        "Dst": np.round(dst, 2),
        "Kp": np.round(np.clip(kp, 0.0, 9.0), 2),
        "IMF_Bz": np.round(bz, 2),
        "Solar_Wind_Speed": np.round(np.clip(speed, 250.0, 950.0), 2),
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
    dst_smooth = pd.Series(dst).rolling(window=5, min_periods=1).mean().values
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
        tec_maps[idx] = np.clip(quiet_tec + positive_storm + negative_storm + auroral_boost + noise, 1.5, 110.0)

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
            return raw_tec[merged["tec_idx"].values], merged[["timestamp", "Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"]].reset_index(drop=True)
        except Exception as exc:
            print(f"[Fallback Triggered] Real download failed: {exc}")
    _, tec_maps, omni_df = generate_synthetic_dataset(START_DATE, END_DATE, GRID_SIZE)
    return tec_maps, omni_df


def identify_storm_phases(dst_series):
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
            if dst_smooth[rec_idx] > -30.0 and np.all(dst_smooth[rec_idx:min(T, rec_idx + 3)] > -30.0):
                break
            phases[rec_idx] = "Recovery"
            rec_idx += 1

    return phases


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
        np.array(time_list),
    )


def build_convlstm_model(seq_len, height, width, num_channels, filters=FILTERS):
    inputs = Input(shape=(seq_len, height, width, num_channels), name="input_sequence")
    x = ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True, activation="tanh")(inputs)
    x = BatchNormalization()(x)
    x = ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True, activation="tanh")(x)
    x = BatchNormalization()(x)
    x = ConvLSTM2D(filters=max(8, filters // 2), kernel_size=(3, 3), padding="same", return_sequences=False, activation="tanh")(x)
    x = BatchNormalization()(x)
    outputs = Conv2D(filters=1, kernel_size=(3, 3), padding="same", activation="linear")(x)
    model = Model(inputs=inputs, outputs=outputs, name="Storm_TEC_ConvLSTM")
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def compute_metrics(y_true, y_pred):
    yt, yp = y_true.ravel(), y_pred.ravel()
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r, _ = pearsonr(yt, yp)
    return rmse, mae, float(r)


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tec_maps, omni_df = load_and_align_data()
    omni_df["Phase"] = identify_storm_phases(omni_df["Dst"].values)

    phase_colors = {"Quiet": "#b8e994", "Initial": "#f6e58d", "Main": "#ff7979", "Recovery": "#7ed6df"}

    # Plot Dst storm phases
    fig, ax = plt.subplots(figsize=(14, 5))
    timestamps = omni_df["timestamp"].values
    phases_arr = omni_df["Phase"].values
    start_idx, shown_labels = 0, set()
    for idx in range(1, len(phases_arr) + 1):
        if idx == len(phases_arr) or phases_arr[idx] != phases_arr[start_idx]:
            ph = phases_arr[start_idx]
            lbl = ph if ph not in shown_labels else None
            shown_labels.add(ph)
            ax.axvspan(timestamps[start_idx], timestamps[idx - 1], color=phase_colors[ph], alpha=0.45, label=lbl)
            start_idx = idx
    ax.plot(timestamps, omni_df["Dst"].values, color="#1e272e", linewidth=1.4, label="Dst Index (nT)")
    ax.axhline(-30, color="gray", linestyle="--", linewidth=0.9)
    ax.axhline(-50, color="darkred", linestyle=":", linewidth=1.0)
    ax.set_title("Geomagnetic Storm Phase Identification using Dst Index", fontweight="bold")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Dst (nT)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="lower left", ncol=4, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig0_dst_storm_phases.png"), dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)

    T, H, W = tec_maps.shape
    param_cols = ["Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"]
    train_end, val_end = int(0.60 * T), int(0.73 * T)

    tec_scaler = MinMaxScaler((0.0, 1.0))
    tec_scaler.fit(tec_maps[:train_end].reshape(-1, 1))
    tec_scaled = tec_scaler.transform(tec_maps.reshape(-1, 1)).reshape(T, H, W).astype(np.float32)

    param_scaler = MinMaxScaler((0.0, 1.0))
    param_scaler.fit(omni_df[param_cols].iloc[:train_end].values)
    params_scaled = param_scaler.transform(omni_df[param_cols].values).astype(np.float32)
    params_grid = np.broadcast_to(params_scaled[:, None, None, :], (T, H, W, len(param_cols)))
    full_grid = np.concatenate([tec_scaled[..., None], params_grid], axis=-1)

    phases_all, times_all = omni_df["Phase"].values, omni_df["timestamp"].values
    X_train, y_train, _, _ = build_sequences(full_grid, tec_scaled, phases_all, times_all, 0, train_end)
    X_val, y_val, _, _ = build_sequences(full_grid, tec_scaled, phases_all, times_all, train_end, val_end)
    X_test, y_test, phase_test, time_test = build_sequences(full_grid, tec_scaled, phases_all, times_all, val_end, T)

    model = build_convlstm_model(SEQ_LEN, H, W, X_train.shape[-1], FILTERS)
    model.summary()

    checkpoint_path = os.path.join(OUTPUT_DIR, "best_convlstm_tec.keras")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, shuffle=True)

    y_pred_scaled = model.predict(X_test, batch_size=BATCH_SIZE)
    y_pers_scaled = X_test[:, -1, :, :, 0:1]

    n_test = len(y_test)
    y_true_tecu = tec_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(n_test, H, W)
    y_pred_tecu = tec_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(n_test, H, W)
    y_pers_tecu = tec_scaler.inverse_transform(y_pers_scaled.reshape(-1, 1)).reshape(n_test, H, W)

    eval_rows = []
    for seg in ["Overall", "Quiet", "Initial", "Main", "Recovery"]:
        mask = np.ones(n_test, dtype=bool) if seg == "Overall" else (phase_test == seg)
        if np.sum(mask) == 0:
            continue
        c_rmse, c_mae, c_r = compute_metrics(y_true_tecu[mask], y_pred_tecu[mask])
        p_rmse, p_mae, p_r = compute_metrics(y_true_tecu[mask], y_pers_tecu[mask])
        eval_rows.append({
            "Phase": seg,
            "Samples": int(np.sum(mask)),
            "ConvLSTM_RMSE": round(c_rmse, 4),
            "Persistence_RMSE": round(p_rmse, 4),
            "ConvLSTM_MAE": round(c_mae, 4),
            "Persistence_MAE": round(p_mae, 4),
            "ConvLSTM_Pearson_r": round(c_r, 4),
            "Persistence_Pearson_r": round(p_r, 4),
        })

    metrics_df = pd.DataFrame(eval_rows)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "evaluation_metrics.csv"), index=False)
    print(metrics_df.to_string(index=False))

    # Save Figure 1: Loss curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(history.history["loss"], label="Train Loss (MSE)")
    axes[0].plot(history.history["val_loss"], label="Val Loss (MSE)")
    axes[0].set_title("Training & Validation MSE Loss")
    axes[0].legend()
    axes[1].plot(history.history["mae"], label="Train MAE")
    axes[1].plot(history.history["val_mae"], label="Val MAE")
    axes[1].set_title("Training & Validation MAE")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig1_loss_curves.png"), dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)

    # Save Figure 2: Side-by-side maps
    phase_order = [p for p in ["Quiet", "Initial", "Main", "Recovery"] if np.any(phase_test == p)]
    fig, axes = plt.subplots(len(phase_order), 3, figsize=(15, 3.6 * len(phase_order)))
    if len(phase_order) == 1:
        axes = np.expand_dims(axes, axis=0)
    vmin_tec, vmax_tec = float(np.percentile(y_true_tecu, 1)), float(np.percentile(y_true_tecu, 99))
    for r_i, ph in enumerate(phase_order):
        idxs = np.where(phase_test == ph)[0]
        s_i = idxs[len(idxs) // 2]
        actual_map, pred_map = y_true_tecu[s_i], y_pred_tecu[s_i]
        diff_map = pred_map - actual_map
        axes[r_i, 0].imshow(actual_map, cmap="jet", extent=[-180, 180, -90, 90], aspect="auto", vmin=vmin_tec, vmax=vmax_tec)
        axes[r_i, 0].set_title(f"{ph} - Actual TEC")
        axes[r_i, 1].imshow(pred_map, cmap="jet", extent=[-180, 180, -90, 90], aspect="auto", vmin=vmin_tec, vmax=vmax_tec)
        axes[r_i, 1].set_title(f"{ph} - Predicted TEC")
        dlim = max(3.0, float(np.percentile(np.abs(diff_map), 98)))
        axes[r_i, 2].imshow(diff_map, cmap="RdBu_r", extent=[-180, 180, -90, 90], aspect="auto", vmin=-dlim, vmax=dlim)
        axes[r_i, 2].set_title(f"{ph} - Error")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig2_phase_tec_maps.png"), dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)

    # Save Figure 3, 4, 5
    lats_grid, lons_grid = np.linspace(87.5, -87.5, H), np.linspace(-180.0, 175.0, W)
    lat_idx, lon_idx = int(np.argmin(np.abs(lats_grid - 15.0))), int(np.argmin(np.abs(lons_grid - 75.0)))
    test_ts = pd.to_datetime(time_test)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(test_ts, y_true_tecu[:, lat_idx, lon_idx], label="Actual TEC")
    ax.plot(test_ts, y_pred_tecu[:, lat_idx, lon_idx], "--", label="ConvLSTM")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig3_tec_timeseries.png"), dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)

    overall_r, _ = pearsonr(y_true_tecu.ravel(), y_pred_tecu.ravel())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true_tecu.ravel()[::10], y_pred_tecu.ravel()[::10], s=6, alpha=0.3)
    ax.set_title(f"Predicted vs Actual TEC (r = {overall_r:.4f})")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig4_scatter_correlation.png"), dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)

    phase_df = metrics_df[metrics_df["Phase"] != "Overall"]
    x_pos = np.arange(len(phase_df))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x_pos - 0.17, phase_df["ConvLSTM_RMSE"], width=0.34, label="ConvLSTM")
    axes[0].bar(x_pos + 0.17, phase_df["Persistence_RMSE"], width=0.34, label="Persistence")
    axes[0].set_xticks(x_pos, phase_df["Phase"])
    axes[0].set_title("RMSE")
    axes[0].legend()
    axes[1].bar(x_pos - 0.17, phase_df["ConvLSTM_MAE"], width=0.34, label="ConvLSTM")
    axes[1].bar(x_pos + 0.17, phase_df["Persistence_MAE"], width=0.34, label="Persistence")
    axes[1].set_xticks(x_pos, phase_df["Phase"])
    axes[1].set_title("MAE")
    axes[1].legend()
    axes[2].bar(x_pos - 0.17, phase_df["ConvLSTM_Pearson_r"], width=0.34, label="ConvLSTM")
    axes[2].bar(x_pos + 0.17, phase_df["Persistence_Pearson_r"], width=0.34, label="Persistence")
    axes[2].set_xticks(x_pos, phase_df["Phase"])
    axes[2].set_title("Pearson r")
    axes[2].legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig5_phase_metrics_bar.png"), dpi=150, format="png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
