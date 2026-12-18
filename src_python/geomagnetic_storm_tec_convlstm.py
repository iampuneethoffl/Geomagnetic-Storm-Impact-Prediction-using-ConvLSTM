"""Geomagnetic Storm Impact Prediction using ConvLSTM.

Streamlit application based on the supplied project code.
The demo uses the project's synthetic dataset (not live observations).
Training samples are generated batch-by-batch to avoid allocating several
hundred megabytes of overlapping sequence arrays in Streamlit Cloud.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path

# Set these before importing TensorFlow to keep CPU thread usage reasonable
# on small Streamlit Cloud instances.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

# Configure Matplotlib before importing pyplot (headless server requirement).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.ioff()

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.layers import (
    Input,
    ConvLSTM2D,
    BatchNormalization,
    Conv2D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
GRID_SIZE = (36, 72)
SEQ_LEN = 12
DEFAULT_EPOCHS = 8
MAX_EPOCHS = 25
# Smaller batch/filter values are deliberate for CPU-only, limited-RAM hosting.
BATCH_SIZE = 4
FILTERS = 16
START_DATE = "2015-02-25"
END_DATE = "2015-03-27"
OUTPUT_DIR = Path("storm_tec_outputs")

st.set_page_config(
    page_title="Geomagnetic Storm Impact Prediction",
    page_icon="🌌",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Synthetic dataset (same underlying approach as the supplied project code)
# -----------------------------------------------------------------------------
def generate_synthetic_dataset(start_date, end_date, grid_size=GRID_SIZE):
    rng = np.random.default_rng(42)
    timestamps = pd.date_range(
        start=start_date,
        end=end_date,
        freq="1h",
        inclusive="left",
    )
    total_hours = len(timestamps)
    height, width = grid_size

    dst = np.full(total_hours, -6.0, dtype=np.float32)
    dst += rng.normal(0, 2.5, total_hours).astype(np.float32)
    bz = rng.normal(0.5, 1.4, total_hours).astype(np.float32)
    speed = 360.0 + rng.normal(0, 15.0, total_hours).astype(np.float32)
    kp = np.clip(
        1.3 + rng.normal(0, 0.35, total_hours), 0.0, 9.0
    ).astype(np.float32)

    def add_storm(
        start_hour,
        ssc_peak,
        min_dst,
        main_duration=12,
        recovery_tau=26.0,
    ):
        shock_length = 6
        for k in range(shock_length):
            idx = start_hour + k
            if 0 <= idx < total_hours:
                fraction = np.sin(np.pi * (k + 1) / (shock_length + 1))
                dst[idx] += ssc_peak * fraction + 8.0
                speed[idx] += 220.0 * (k + 1) / shock_length
                bz[idx] += 4.0 * fraction
                kp[idx] = np.clip(kp[idx] + 2.5, 0, 9)

        main_start = start_hour + shock_length
        for k in range(main_duration):
            idx = main_start + k
            if 0 <= idx < total_hours:
                progress = (k + 1) / main_duration
                dst[idx] = min_dst * (progress ** 1.15) + rng.normal(0, 3.0)
                bz[idx] = (
                    -18.0 * np.sin(np.pi * progress)
                    - 4.0
                    + rng.normal(0, 1.2)
                )
                speed[idx] = 630.0 + 90.0 * progress + rng.normal(0, 15.0)
                kp[idx] = np.clip(
                    4.5 + 3.8 * progress + rng.normal(0, 0.3), 0, 9
                )

        recovery_start = main_start + main_duration
        for k in range(110):
            idx = recovery_start + k
            if 0 <= idx < total_hours:
                decay = np.exp(-k / recovery_tau)
                dst[idx] = (
                    min_dst * decay
                    - 8.0 * (1.0 - decay)
                    + rng.normal(0, 2.5)
                )
                bz[idx] = -3.0 * decay + rng.normal(0, 1.2)
                speed[idx] = 370.0 + 280.0 * decay + rng.normal(0, 12.0)
                kp[idx] = np.clip(
                    1.5 + 4.5 * decay + rng.normal(0, 0.3), 0, 9
                )

    add_storm(180, 22.0, -135.0, main_duration=11, recovery_tau=22.0)
    add_storm(455, 12.0, -68.0, main_duration=8, recovery_tau=14.0)
    add_storm(570, 26.0, -215.0, main_duration=13, recovery_tau=28.0)

    omni_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Dst": np.round(dst, 2),
            "Kp": np.round(np.clip(kp, 0.0, 9.0), 2),
            "IMF_Bz": np.round(bz, 2),
            "Solar_Wind_Speed": np.round(np.clip(speed, 250.0, 950.0), 2),
        }
    )

    latitudes = np.linspace(87.5, -87.5, height, dtype=np.float32)
    longitudes = np.linspace(-180.0, 175.0, width, dtype=np.float32)
    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)

    eia_north = np.exp(-((lat_grid - 15.0) ** 2) / (2 * 13.0 ** 2))
    eia_south = np.exp(-((lat_grid + 15.0) ** 2) / (2 * 13.0 ** 2))
    equatorial_base = np.exp(-(lat_grid ** 2) / (2 * 28.0 ** 2))
    lat_structure = 8.0 + 26.0 * (
        0.65 * eia_north + 0.60 * eia_south + 0.35 * equatorial_base
    )
    auroral_mask = np.exp(-((np.abs(lat_grid) - 66.0) ** 2) / (2 * 6.0 ** 2))
    midlat_mask = np.exp(-((np.abs(lat_grid) - 42.0) ** 2) / (2 * 14.0 ** 2))

    tec_maps = np.zeros((total_hours, height, width), dtype=np.float32)
    dst_smooth = (
        pd.Series(dst).rolling(window=5, min_periods=1).mean().values
    )
    dst_rate = np.gradient(dst_smooth)

    for idx, timestamp in enumerate(timestamps):
        utc_hour = timestamp.hour + timestamp.minute / 60.0
        subsolar_lon = (12.0 - utc_hour) * 15.0
        local_angle = np.deg2rad(lon_grid - subsolar_lon)
        diurnal = 0.42 + 0.58 * np.maximum(
            0.0, np.cos(local_angle - np.deg2rad(30.0))
        )
        quiet_tec = lat_structure * diurnal

        positive_trigger = max(0.0, -bz[idx] / 20.0) * (
            1.0 if dst_rate[idx] < -1.0 else 0.4
        )
        if dst[idx] > 10.0:
            positive_trigger += 0.25
        positive_storm = (
            14.0
            * positive_trigger
            * (0.7 * eia_north + 0.7 * eia_south)
            * diurnal
        )
        negative_strength = max(0.0, (-dst_smooth[idx] - 40.0) / 160.0)
        negative_storm = (
            -11.0
            * negative_strength
            * midlat_mask
            * (0.5 + 0.5 * diurnal)
        )
        auroral_boost = 10.0 * (kp[idx] / 9.0) * auroral_mask
        noise = rng.normal(0.0, 0.7, size=(height, width)).astype(np.float32)
        tec_maps[idx] = np.clip(
            quiet_tec + positive_storm + negative_storm + auroral_boost + noise,
            1.5,
            110.0,
        )

    return timestamps, tec_maps, omni_df


def identify_storm_phases(dst_series):
    dst = np.asarray(dst_series, dtype=np.float32)
    total = len(dst)
    phases = np.array(["Quiet"] * total, dtype=object)
    dst_smooth = (
        pd.Series(dst)
        .rolling(window=3, center=True, min_periods=1)
        .mean()
        .values
    )
    below_threshold = dst_smooth <= -50.0
    storm_windows = []
    i = 0

    while i < total:
        if below_threshold[i]:
            start = i
            while i < total and below_threshold[i]:
                i += 1
            end = i - 1
            if storm_windows and start - storm_windows[-1][1] <= 24:
                storm_windows[-1] = (storm_windows[-1][0], end)
            else:
                storm_windows.append((start, end))
        else:
            i += 1

    for core_start, core_end in storm_windows:
        minimum_idx = core_start + int(
            np.argmin(dst_smooth[core_start : core_end + 1])
        )
        main_start = core_start
        while (
            main_start > 0
            and dst_smooth[main_start - 1] > dst_smooth[main_start]
            and dst_smooth[main_start] < 0.0
        ):
            main_start -= 1
            if core_start - main_start > 15:
                break
        phases[main_start : minimum_idx + 1] = "Main"

        initial_start = main_start
        while initial_start > 0 and main_start - initial_start < 12:
            if dst[initial_start - 1] > 2.0 or dst_smooth[initial_start - 1] > 0.0:
                initial_start -= 1
            else:
                break
        if initial_start < main_start:
            phases[initial_start:main_start] = "Initial"

        recovery_idx = minimum_idx + 1
        while recovery_idx < total:
            window_end = min(total, recovery_idx + 3)
            if (
                dst_smooth[recovery_idx] > -30.0
                and np.all(dst_smooth[recovery_idx:window_end] > -30.0)
            ):
                break
            phases[recovery_idx] = "Recovery"
            recovery_idx += 1

    return phases


def make_tf_dataset(full_grid, tec_scaled, start_idx, end_idx, shuffle=False):
    """Build a finite tf.data dataset without materializing all overlapping X rows."""
    total_hours, height, width, num_channels = full_grid.shape
    sample_indices = np.arange(
        start_idx + SEQ_LEN,
        end_idx,
        dtype=np.int32,
    )
    if len(sample_indices) == 0:
        raise ValueError(
            f"No samples available for split {start_idx}:{end_idx}. "
            "Check the date range and split settings."
        )

    output_signature = (
        tf.TensorSpec(
            shape=(SEQ_LEN, height, width, num_channels),
            dtype=tf.float32,
        ),
        tf.TensorSpec(shape=(height, width, 1), dtype=tf.float32),
    )
    generator_state = {"iteration": 0}

    def sample_generator():
        ordered_indices = sample_indices.copy()
        if shuffle:
            rng = np.random.default_rng(42 + generator_state["iteration"])
            rng.shuffle(ordered_indices)
            generator_state["iteration"] += 1

        for target_idx in ordered_indices:
            input_sequence = full_grid[target_idx - SEQ_LEN : target_idx]
            target_map = tec_scaled[target_idx, ..., np.newaxis]
            yield input_sequence, target_map

    dataset = tf.data.Dataset.from_generator(
        sample_generator,
        output_signature=output_signature,
    )
    dataset = dataset.batch(BATCH_SIZE, drop_remainder=False)

    # Limit the data pipeline's worker threads and prefetch only one batch.
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    dataset = dataset.with_options(options).prefetch(1)
    return dataset, sample_indices


# -----------------------------------------------------------------------------
# ConvLSTM model and metrics
# -----------------------------------------------------------------------------
def build_convlstm_model(seq_len, height, width, num_channels):
    inputs = Input(
        shape=(seq_len, height, width, num_channels),
        name="input_sequence",
    )
    x = ConvLSTM2D(
        FILTERS,
        (3, 3),
        padding="same",
        return_sequences=True,
        activation="tanh",
    )(inputs)
    x = BatchNormalization()(x)
    x = ConvLSTM2D(
        FILTERS,
        (3, 3),
        padding="same",
        return_sequences=True,
        activation="tanh",
    )(x)
    x = BatchNormalization()(x)
    x = ConvLSTM2D(
        max(8, FILTERS // 2),
        (3, 3),
        padding="same",
        return_sequences=False,
        activation="tanh",
    )(x)
    x = BatchNormalization()(x)
    outputs = Conv2D(1, (3, 3), padding="same", activation="linear")(x)

    model = Model(inputs=inputs, outputs=outputs, name="Storm_TEC_ConvLSTM")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


def calculate_metrics(y_true, y_pred):
    true_values = np.asarray(y_true, dtype=np.float32).ravel()
    pred_values = np.asarray(y_pred, dtype=np.float32).ravel()
    rmse = float(np.sqrt(mean_squared_error(true_values, pred_values)))
    mae = float(mean_absolute_error(true_values, pred_values))
    if np.std(true_values) == 0 or np.std(pred_values) == 0:
        correlation = float("nan")
    else:
        correlation = float(pearsonr(true_values, pred_values)[0])
    return rmse, mae, correlation


class StreamlitTrainingProgress(tf.keras.callbacks.Callback):
    """Updates the Streamlit progress bar once per completed training epoch."""

    def __init__(self, progress_bar, status_area, total_epochs):
        super().__init__()
        self.progress_bar = progress_bar
        self.status_area = status_area
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        fraction = min(1.0, (epoch + 1) / max(1, self.total_epochs))
        loss = logs.get("loss", float("nan"))
        val_loss = logs.get("val_loss", float("nan"))
        message = (
            f"Epoch {epoch + 1}/{self.total_epochs}  |  "
            f"Loss: {loss:.5f}  |  Validation loss: {val_loss:.5f}"
        )
        self.progress_bar.progress(int(fraction * 100), text=message)
        self.status_area.write(message)


# -----------------------------------------------------------------------------
# Visualizations
# -----------------------------------------------------------------------------
def save_figures(
    timestamps,
    omni_df,
    phase_test,
    time_test,
    y_true,
    y_pred,
    history,
    metrics_df,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []

    # Figure 0: Dst index and identified storm phases.
    phase_colors = {
        "Quiet": "#b8e994",
        "Initial": "#f6e58d",
        "Main": "#ff7979",
        "Recovery": "#7ed6df",
    }
    fig, ax = plt.subplots(figsize=(14, 5))
    phase_values = omni_df["Phase"].values
    start_idx, shown_labels = 0, set()
    for idx in range(1, len(phase_values) + 1):
        if idx == len(phase_values) or phase_values[idx] != phase_values[start_idx]:
            phase = phase_values[start_idx]
            label = phase if phase not in shown_labels else None
            shown_labels.add(phase)
            ax.axvspan(
                timestamps[start_idx],
                timestamps[idx - 1],
                color=phase_colors[phase],
                alpha=0.45,
                label=label,
            )
            start_idx = idx
    ax.plot(
        timestamps,
        omni_df["Dst"].values,
        color="#1e272e",
        linewidth=1.4,
        label="Dst Index (nT)",
    )
    ax.axhline(-30, color="gray", linestyle="--", linewidth=0.9)
    ax.axhline(-50, color="darkred", linestyle=":", linewidth=1.0)
    ax.set_title(
        "Geomagnetic Storm Phase Identification using Dst Index",
        fontweight="bold",
    )
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Dst (nT)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="lower left", ncol=4, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = OUTPUT_DIR / "fig0_dst_storm_phases.png"
    fig.savefig(path, dpi=130, format="png", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # Figure 1: Training and validation curves.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(history["loss"], label="Train Loss (MSE)")
    axes[0].plot(history["val_loss"], label="Validation Loss (MSE)")
    axes[0].set_title("Training and Validation MSE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["mae"], label="Train MAE")
    axes[1].plot(history["val_mae"], label="Validation MAE")
    axes[1].set_title("Training and Validation MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    path = OUTPUT_DIR / "fig1_loss_curves.png"
    fig.savefig(path, dpi=130, format="png", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # Figure 2: Actual, predicted and error TEC maps by storm phase.
    phase_order = [
        phase
        for phase in ["Quiet", "Initial", "Main", "Recovery"]
        if np.any(phase_test == phase)
    ]
    row_count = max(1, len(phase_order))
    fig, axes = plt.subplots(
        row_count,
        3,
        figsize=(15, 3.6 * row_count),
        squeeze=False,
    )
    if phase_order:
        vmin_tec = float(np.percentile(y_true, 1))
        vmax_tec = float(np.percentile(y_true, 99))
        for row_idx, phase in enumerate(phase_order):
            indices = np.where(phase_test == phase)[0]
            sample_idx = indices[len(indices) // 2]
            actual_map = y_true[sample_idx]
            predicted_map = y_pred[sample_idx]
            difference_map = predicted_map - actual_map
            axes[row_idx, 0].imshow(
                actual_map,
                cmap="jet",
                extent=[-180, 180, -90, 90],
                aspect="auto",
                vmin=vmin_tec,
                vmax=vmax_tec,
            )
            axes[row_idx, 0].set_title(f"{phase} - Actual TEC")
            axes[row_idx, 1].imshow(
                predicted_map,
                cmap="jet",
                extent=[-180, 180, -90, 90],
                aspect="auto",
                vmin=vmin_tec,
                vmax=vmax_tec,
            )
            axes[row_idx, 1].set_title(f"{phase} - Predicted TEC")
            limit = max(3.0, float(np.percentile(np.abs(difference_map), 98)))
            axes[row_idx, 2].imshow(
                difference_map,
                cmap="RdBu_r",
                extent=[-180, 180, -90, 90],
                aspect="auto",
                vmin=-limit,
                vmax=limit,
            )
            axes[row_idx, 2].set_title(f"{phase} - Prediction Error")
    else:
        axes[0, 0].text(0.5, 0.5, "No storm phases in test split", ha="center", va="center")
        for ax in axes[0, 1:]:
            ax.axis("off")
    fig.tight_layout()
    path = OUTPUT_DIR / "fig2_phase_tec_maps.png"
    fig.savefig(path, dpi=130, format="png", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # Figure 3: TEC time series at a representative location.
    latitudes = np.linspace(87.5, -87.5, y_true.shape[1])
    longitudes = np.linspace(-180.0, 175.0, y_true.shape[2])
    lat_idx = int(np.argmin(np.abs(latitudes - 15.0)))
    lon_idx = int(np.argmin(np.abs(longitudes - 75.0)))
    test_timestamps = pd.to_datetime(time_test)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(test_timestamps, y_true[:, lat_idx, lon_idx], label="Actual TEC")
    ax.plot(
        test_timestamps,
        y_pred[:, lat_idx, lon_idx],
        "--",
        label="ConvLSTM Prediction",
    )
    ax.set_title("Actual vs Predicted TEC at 15°N, 75°E")
    ax.set_xlabel("Time")
    ax.set_ylabel("TEC Units")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = OUTPUT_DIR / "fig3_tec_timeseries.png"
    fig.savefig(path, dpi=130, format="png", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # Figure 4: Prediction correlation.
    correlation = calculate_metrics(y_true, y_pred)[2]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true.ravel()[::10], y_pred.ravel()[::10], s=6, alpha=0.3)
    ax.set_title(f"Predicted vs Actual TEC (r = {correlation:.4f})")
    ax.set_xlabel("Actual TEC")
    ax.set_ylabel("Predicted TEC")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = OUTPUT_DIR / "fig4_scatter_correlation.png"
    fig.savefig(path, dpi=130, format="png", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # Figure 5: Error metric comparison by storm phase.
    phase_df = metrics_df[metrics_df["Phase"] != "Overall"].copy()
    x_pos = np.arange(len(phase_df))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, title in zip(
        axes,
        ["RMSE", "MAE", "Pearson_r"],
        [
            "RMSE by Storm Phase",
            "MAE by Storm Phase",
            "Pearson Correlation by Storm Phase",
        ],
    ):
        if not phase_df.empty:
            ax.bar(
                x_pos - 0.17,
                phase_df[f"ConvLSTM_{metric}"],
                width=0.34,
                label="ConvLSTM",
            )
            ax.bar(
                x_pos + 0.17,
                phase_df[f"Persistence_{metric}"],
                width=0.34,
                label="Persistence",
            )
            ax.set_xticks(x_pos, phase_df["Phase"])
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No phase samples", ha="center", va="center")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = OUTPUT_DIR / "fig5_phase_metrics_bar.png"
    fig.savefig(path, dpi=130, format="png", bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    return paths


# -----------------------------------------------------------------------------
# Experiment pipeline (memory-efficient sequence loading)
# -----------------------------------------------------------------------------
def run_experiment(epochs, progress_bar, status_area):
    np.random.seed(42)
    tf.random.set_seed(42)
    tf.keras.backend.clear_session()
    gc.collect()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    status_area.write("Generating the synthetic TEC and geomagnetic dataset...")
    timestamps, tec_maps, omni_df = generate_synthetic_dataset(
        START_DATE,
        END_DATE,
        GRID_SIZE,
    )
    omni_df["Phase"] = identify_storm_phases(omni_df["Dst"].values)

    total_hours, height, width = tec_maps.shape
    parameter_columns = ["Dst", "Kp", "IMF_Bz", "Solar_Wind_Speed"]
    train_end = int(0.60 * total_hours)
    validation_end = int(0.73 * total_hours)

    status_area.write("Scaling the TEC maps and geomagnetic parameters...")
    tec_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    tec_scaler.fit(tec_maps[:train_end].reshape(-1, 1))
    tec_scaled = tec_scaler.transform(
        tec_maps.reshape(-1, 1)
    ).reshape(total_hours, height, width).astype(np.float32)
    del tec_maps
    gc.collect()

    parameter_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    parameter_scaler.fit(omni_df[parameter_columns].iloc[:train_end].values)
    parameters_scaled = parameter_scaler.transform(
        omni_df[parameter_columns].values
    ).astype(np.float32)

    # Allocate the model input once. Avoid creating a repeated 4-D broadcast
    # array and avoid constructing separate X_train/X_val/X_test sequence arrays.
    full_grid = np.empty(
        (total_hours, height, width, 1 + len(parameter_columns)),
        dtype=np.float32,
    )
    full_grid[..., 0] = tec_scaled
    for column_idx in range(len(parameter_columns)):
        full_grid[..., column_idx + 1] = parameters_scaled[:, column_idx, None, None]
    del parameters_scaled
    gc.collect()

    train_ds, train_indices = make_tf_dataset(
        full_grid, tec_scaled, 0, train_end, shuffle=True
    )
    val_ds, val_indices = make_tf_dataset(
        full_grid, tec_scaled, train_end, validation_end, shuffle=False
    )
    test_ds, test_indices = make_tf_dataset(
        full_grid, tec_scaled, validation_end, total_hours, shuffle=False
    )

    train_steps = math.ceil(len(train_indices) / BATCH_SIZE)
    val_steps = math.ceil(len(val_indices) / BATCH_SIZE)
    test_steps = math.ceil(len(test_indices) / BATCH_SIZE)

    status_area.write("Building the ConvLSTM model...")
    model = build_convlstm_model(
        SEQ_LEN,
        height,
        width,
        full_grid.shape[-1],
    )
    checkpoint_path = OUTPUT_DIR / "best_convlstm_tec.keras"
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=0,
        ),
        StreamlitTrainingProgress(progress_bar, status_area, epochs),
    ]

    status_area.write("Training the ConvLSTM model. Keep this page open...")
    history_object = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=0,
    )

    status_area.write("Predicting the test period and calculating evaluation metrics...")
    test_x_ds = test_ds.map(lambda features, target: features)
    predicted_scaled = model.predict(
        test_x_ds,
        steps=test_steps,
        verbose=0,
    )

    # Only the compact target/persistence arrays for the test split are created.
    # No large overlapping training or validation sequence arrays are stored.
    y_test_scaled = tec_scaled[test_indices]
    persistence_scaled = full_grid[test_indices - 1, :, :, 0]
    test_count = len(test_indices)

    y_true = tec_scaler.inverse_transform(
        y_test_scaled.reshape(-1, 1)
    ).reshape(test_count, height, width)
    y_pred = tec_scaler.inverse_transform(
        predicted_scaled.reshape(-1, 1)
    ).reshape(test_count, height, width)
    persistence_pred = tec_scaler.inverse_transform(
        persistence_scaled.reshape(-1, 1)
    ).reshape(test_count, height, width)

    phase_test = omni_df["Phase"].values[test_indices]
    time_test = timestamps[test_indices]
    evaluation_rows = []
    for segment in ["Overall", "Quiet", "Initial", "Main", "Recovery"]:
        mask = (
            np.ones(test_count, dtype=bool)
            if segment == "Overall"
            else (phase_test == segment)
        )
        if not np.any(mask):
            continue

        conv_rmse, conv_mae, conv_corr = calculate_metrics(
            y_true[mask], y_pred[mask]
        )
        pers_rmse, pers_mae, pers_corr = calculate_metrics(
            y_true[mask], persistence_pred[mask]
        )
        evaluation_rows.append(
            {
                "Phase": segment,
                "Samples": int(np.sum(mask)),
                "ConvLSTM_RMSE": round(conv_rmse, 4),
                "Persistence_RMSE": round(pers_rmse, 4),
                "ConvLSTM_MAE": round(conv_mae, 4),
                "Persistence_MAE": round(pers_mae, 4),
                "ConvLSTM_Pearson_r": round(conv_corr, 4),
                "Persistence_Pearson_r": round(pers_corr, 4),
            }
        )

    metrics_df = pd.DataFrame(evaluation_rows)
    metrics_df.to_csv(OUTPUT_DIR / "evaluation_metrics.csv", index=False)
    history = {
        key: [float(value) for value in values]
        for key, values in history_object.history.items()
    }

    status_area.write("Creating result visualizations and saving the trained model...")
    figure_paths = save_figures(
        timestamps,
        omni_df,
        phase_test,
        time_test,
        y_true,
        y_pred,
        history,
        metrics_df,
    )

    final_model_path = OUTPUT_DIR / "final_convlstm_tec.keras"
    model.save(final_model_path)

    result = {
        "metrics": metrics_df,
        "figures": figure_paths,
        "history": history,
        "model_path": final_model_path,
        "train_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "test_samples": len(test_indices),
        "hours": total_hours,
        "epochs_completed": len(history.get("loss", [])),
        "batch_size": BATCH_SIZE,
        "filters": FILTERS,
    }

    # Release references to training data and model before Streamlit renders
    # the result tabs; retain only metrics, graph files, and model file path.
    del train_ds, val_ds, test_ds, test_x_ds
    del full_grid, tec_scaled, y_test_scaled, persistence_scaled
    del y_true, y_pred, persistence_pred, predicted_scaled
    gc.collect()
    return result


# -----------------------------------------------------------------------------
# Streamlit interface
# -----------------------------------------------------------------------------
st.title("🌌 Geomagnetic Storm Impact Prediction")
st.subheader("ConvLSTM-based Total Electron Content (TEC) Analysis")
st.write(
    "This application trains a ConvLSTM model to estimate TEC maps from recent "
    "TEC and geomagnetic parameter sequences, then compares its results with "
    "a persistence baseline."
)
st.info(
    "**Dataset notice:** This version uses synthetic data generated by the "
    "project code. The outputs are for an academic demonstration and are not "
    "operational space-weather forecasts."
)

with st.sidebar:
    st.header("Experiment settings")
    epochs_to_run = st.slider(
        "Training epochs",
        min_value=1,
        max_value=MAX_EPOCHS,
        value=DEFAULT_EPOCHS,
    )
    st.write(f"Grid size: {GRID_SIZE[0]} × {GRID_SIZE[1]}")
    st.write(f"Sequence length: {SEQ_LEN} hours")
    st.write(f"Batch size: {BATCH_SIZE}")
    st.write(f"ConvLSTM filters: {FILTERS}")
    st.caption(f"Period: {START_DATE} to {END_DATE}")

st.caption(
    "Training is started only when you press the button. On the free CPU "
    "instance, training can take several minutes."
)
run_clicked = st.button(
    "▶ Run ConvLSTM experiment",
    type="primary",
    use_container_width=True,
)

if run_clicked:
    progress_bar = st.progress(0, text="Preparing experiment...")
    status_area = st.empty()
    try:
        results = run_experiment(
            epochs_to_run,
            progress_bar,
            status_area,
        )
        st.session_state["experiment_results"] = results
        progress_bar.progress(100, text="Experiment completed.")
        status_area.success("Experiment completed successfully.")
    except Exception as exc:
        progress_bar.empty()
        status_area.error("The experiment could not be completed.")
        st.exception(exc)

results = st.session_state.get("experiment_results")
if results:
    metrics_df = results["metrics"]
    overall = metrics_df[metrics_df["Phase"] == "Overall"]

    st.divider()
    st.header("Experiment results")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Training samples", results["train_samples"])
    col2.metric("Validation samples", results["validation_samples"])
    col3.metric("Testing samples", results["test_samples"])
    col4.metric("Epochs completed", results["epochs_completed"])

    if not overall.empty:
        row = overall.iloc[0]
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("ConvLSTM RMSE", f"{row['ConvLSTM_RMSE']:.4f}")
        metric2.metric("ConvLSTM MAE", f"{row['ConvLSTM_MAE']:.4f}")
        metric3.metric("ConvLSTM Pearson r", f"{row['ConvLSTM_Pearson_r']:.4f}")

    tab_results, tab_visuals, tab_files = st.tabs(
        ["Evaluation table", "Visualizations", "Model and files"]
    )

    with tab_results:
        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download evaluation metrics (CSV)",
            data=csv_bytes,
            file_name="evaluation_metrics.csv",
            mime="text/csv",
        )

    with tab_visuals:
        figure_titles = [
            "Storm phases from Dst index",
            "Training and validation curves",
            "Actual, predicted and error TEC maps",
            "TEC time-series comparison",
            "Actual versus predicted TEC correlation",
            "Metric comparison across storm phases",
        ]
        for title, figure_path in zip(figure_titles, results["figures"]):
            st.subheader(title)
            st.image(str(figure_path), use_container_width=True)

    with tab_files:
        st.write("Saved output folder: `storm_tec_outputs/`")
        model_path = Path(results["model_path"])
        if model_path.exists():
            st.download_button(
                "Download trained ConvLSTM model",
                data=model_path.read_bytes(),
                file_name="final_convlstm_tec.keras",
                mime="application/octet-stream",
            )
        st.write("Generated files:")
        if OUTPUT_DIR.exists():
            for output_file in sorted(OUTPUT_DIR.iterdir()):
                if output_file.is_file():
                    st.write(f"- `{output_file.name}`")
else:
    st.caption(
        "Choose the number of epochs in the sidebar, then press "
        "**Run ConvLSTM experiment** to begin."
    )
