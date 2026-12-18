# Geomagnetic Storm Impact Prediction using ConvLSTM

A deep learning project for spatio-temporal forecasting of global ionospheric Total Electron Content (TEC) maps during geomagnetic storms using a ConvLSTM2D encoder architecture in TensorFlow/Keras.

## Overview

Space weather disturbances—such as solar flares and Coronal Mass Ejections (CMEs)—trigger geomagnetic storms that strongly alter Earth's ionosphere. Sudden spikes or depletions in TEC can degrade GPS/GNSS accuracy, satellite communication, and aviation navigation.

This project builds a complete, zero-cost Google Colab and Python pipeline that:

1. **Loads & Aligns Data:** Downloads and parses global IONEX TEC maps (CODE/IGS) and hourly solar wind / geomagnetic parameters (**Dst, Kp, IMF Bz, Solar Wind Speed**) from NASA OMNIWeb. Includes a built-in realistic synthetic fallback (`USE_SYNTHETIC_DATA = True`) so the entire pipeline runs end-to-end without requiring NASA/CDDIS login credentials.
2. **Identifies Storm Phases:** Automatically labels every hourly timestamp into **Quiet**, **Initial (SSC)**, **Main**, and **Recovery** phases based on the Dst index.
3. **Preprocesses Spatio-Temporal Grids:** Fits `MinMaxScaler` on training data only, broadcasts storm parameters across the `(lat, lon)` grid as extra channels, creates 12-hour sliding-window sequences, and performs chronological Train / Validation / Test splitting (keeping one full storm in the test set).
4. **Trains a ConvLSTM2D Model:** Uses a 3-layer ConvLSTM2D + BatchNormalization encoder followed by a Conv2D output layer with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
5. **Evaluates & Visualizes Results:** Compares ConvLSTM against a **Persistence baseline** (`next map = last map`) using **RMSE**, **MAE**, and **Pearson correlation (r)** overall and per storm phase, and saves all figures and tables.

## Repository Structure

```text
├── notebooks/
│   └── Geomagnetic_Storm_TEC_ConvLSTM.ipynb   # Ready-to-run Google Colab notebook (12 cells)
├── src_python/
│   └── geomagnetic_storm_tec_convlstm.py      # Standalone Python script version
├── docs/
│   └── REPORT_AND_VIVA.md                     # Project report outline, concepts, 15 viva Q&A, future work
├── requirements.txt                           # Python dependencies
└── README.md
```

## Quickstart

### Option 1: Google Colab (Recommended — Free GPU)
1. Upload `notebooks/Geomagnetic_Storm_TEC_ConvLSTM.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Enable GPU via **Runtime > Change runtime type > T4 GPU**.
3. Run cells 1 to 12 in order.
   - By default, `USE_SYNTHETIC_DATA = True` is enabled so it runs immediately with zero login.
   - Set `USE_SYNTHETIC_DATA = False` in Cell 2 to try downloading real CODE IONEX and NASA OMNIWeb data (with automatic fallback if a server requires login).

### Option 2: Local Python Environment
```bash
pip install -r requirements.txt
python src_python/geomagnetic_storm_tec_convlstm.py
```

## Storm Phase Classification Rules (Dst Index)

- **Quiet:** `Dst > -30 nT` with no storm onset or recovery trend.
- **Initial Phase (SSC):** `Dst` rises briefly above normal due to solar wind magnetopause compression before the steep drop.
- **Main Phase:** `Dst` falls sharply below `-50 nT` down to the storm minimum (`Dst_min`).
- **Recovery Phase:** After `Dst_min`, `Dst` rises gradually back toward `0 nT` until returning to the quiet range.

## Generated Outputs

All outputs are saved in `storm_tec_outputs/`:
- `evaluation_metrics.csv` — Overall and phase-wise RMSE, MAE, Pearson r (ConvLSTM vs Persistence)
- `best_convlstm_tec.keras` — Saved best ConvLSTM model weights
- `fig0_dst_storm_phases.png` — Dst time series with the 4 storm phases shaded
- `fig1_loss_curves.png` — Training and validation MSE & MAE curves
- `fig2_phase_tec_maps.png` — Side-by-side Actual, Predicted, and Error TEC maps for each phase
- `fig3_tec_timeseries.png` — Single-location TEC time series (~15°N, 75°E over India) with shaded phases
- `fig4_scatter_correlation.png` — Scatter plot of Predicted vs Actual TEC with Pearson correlation
- `fig5_phase_metrics_bar.png` — Grouped bar charts of RMSE, MAE, and Pearson r per phase
