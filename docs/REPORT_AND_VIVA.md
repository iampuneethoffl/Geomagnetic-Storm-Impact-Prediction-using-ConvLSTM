# Project Report Outline, Concepts & Viva Preparation

## 1. Project Report Outline

### 1.1 Abstract
Geomagnetic storms caused by solar wind disturbances strongly disturb Earth's ionosphere and cause sudden changes in Total Electron Content (TEC). These variations degrade GPS navigation accuracy, satellite communication, and radio signals. In this project, a Convolutional Long Short-Term Memory (ConvLSTM2D) deep learning model is built to forecast global ionospheric TEC maps one hour ahead using past TEC maps and space-weather parameters (Dst, Kp, IMF Bz, and solar wind speed). Every hour in the dataset is labeled into Quiet, Initial, Main, and Recovery storm phases using the Dst index. Compared against a persistence baseline on an unseen storm test set, the ConvLSTM model achieves lower RMSE and MAE and higher Pearson correlation across storm phases.

### 1.2 Introduction
- Space weather describes how solar flares and Coronal Mass Ejections (CMEs) interact with Earth's magnetic field and upper atmosphere.
- The ionosphere (roughly 60–1,000 km altitude) contains free electrons that bend and delay GNSS/GPS radio signals.
- Measuring and predicting TEC helps aviation, defense, telecom, and satellite operators reduce positioning errors during severe geomagnetic storms.
- Deep learning models that handle both space (latitude x longitude grids) and time (hourly evolution) are well suited for global TEC forecasting.

### 1.3 Problem Statement
Given a sequence of global hourly TEC maps along with key geomagnetic and solar wind drivers (Dst, Kp, IMF Bz, and solar wind speed) over the past 12 hours, predict the global spatial TEC map for the next hour and evaluate prediction accuracy separately across Quiet, Initial, Main, and Recovery storm phases.

### 1.4 Literature Review Points
1. **Empirical Models (IRI, Klobuchar, NeQuick):** Useful for quiet monthly average conditions, but fail to capture sudden storm-time enhancements and depletions.
2. **Traditional Time-Series & ML Models (ARIMA, MLP, SVR, LSTM):** Can model TEC at a single GPS station, but lose spatial relationships across latitudes and longitudes.
3. **CNN-only Models:** Capture 2D spatial patterns like the Equatorial Ionization Anomaly (EIA), but cannot directly remember multi-hour temporal storm progression.
4. **ConvLSTM Architectures:** Replace matrix multiplications inside LSTM gates with 2D convolutions, allowing simultaneous learning of spatial grids and temporal storm dynamics.
5. **Multi-Driver Input Fusion:** Combining solar wind (IMF Bz, speed) and geomagnetic indices (Dst, Kp) with TEC maps improves accuracy during storm onset and main phases.

### 1.5 Dataset
- **Ionospheric Data:** Global 2D TEC maps in IONEX format (CODE/IGS/NASA CDDIS) resampled to a uniform latitude-longitude grid (`36 x 72`, 5-degree resolution), with a physically realistic synthetic generator fallback (`USE_SYNTHETIC_DATA = True`).
- **Space-Weather Data:** Hourly **Dst**, **Kp**, **IMF Bz (GSM)**, and **Solar Wind Speed** from NASA OMNIWeb.
- **Alignment & Split:** Both sources aligned on exact hourly UTC timestamps over 30 days (720 hours) and split chronologically without shuffling into Train (60%), Validation (13%), and Test (27%, containing one complete geomagnetic storm).

### 1.6 Methodology
1. **Data Collection & Alignment:** Load/generate hourly TEC grids and OMNIWeb parameters on matching UTC timestamps.
2. **Storm Phase Labeling:** Classify every hour into Quiet, Initial, Main, or Recovery using Dst rules.
3. **Preprocessing:** Fit `MinMaxScaler` on training data only; broadcast normalized storm parameters onto `(H, W)` grids to form 5-channel frames `[TEC, Dst, Kp, IMF_Bz, Solar_Wind_Speed]`.
4. **Sequence Windowing:** Create sliding windows of 12 past hours (`12 x H x W x 5`) predicting the next hour's TEC map (`H x W x 1`).
5. **Training & Evaluation:** Train the ConvLSTM model with MSE loss, Adam optimizer, and callbacks (`EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`); evaluate in TECU against a persistence baseline overall and phase-wise.

### 1.7 Model Architecture
- **Input Layer:** `(12, 36, 72, 5)`
- **Layer 1:** `ConvLSTM2D(32 filters, 3x3 kernel, padding='same', return_sequences=True)` + `BatchNormalization`
- **Layer 2:** `ConvLSTM2D(32 filters, 3x3 kernel, padding='same', return_sequences=True)` + `BatchNormalization`
- **Layer 3:** `ConvLSTM2D(16 filters, 3x3 kernel, padding='same', return_sequences=False)` + `BatchNormalization`
- **Output Layer:** `Conv2D(1 filter, 3x3 kernel, padding='same', activation='linear')` -> predicted `(36, 72, 1)` TEC map.

### 1.8 Results & Conclusion
The ConvLSTM2D encoder architecture captures both spatial structures (moving daytime TEC peak and Equatorial Ionization Anomaly) and temporal storm dynamics driven by IMF Bz, solar wind speed, Kp, and Dst. Phase-wise evaluation in `evaluation_metrics.csv` confirms that ConvLSTM outperforms the persistence baseline across Quiet, Initial, Main, and Recovery phases.

---

## 2. Simple Explanations of Key Concepts

- **TEC (Total Electron Content):** The total number of free electrons along a 1 square meter column between a GPS satellite and a ground receiver, measured in TECU (`1 TECU = 10^16 electrons/m^2`). Higher TEC causes larger GPS signal delays.
- **Dst Index (Disturbance Storm Time):** Measures disturbances in Earth's equatorial horizontal magnetic field in nanoTesla (nT). Normal quiet values stay above `-30 nT`; intense geomagnetic storms push Dst below `-50 nT` to `-200+ nT`.
- **Four Storm Phases:**
  - **Quiet:** Normal conditions (`Dst > -30 nT`), dominated by the daily solar cycle.
  - **Initial Phase (SSC):** Fast solar wind compresses Earth's magnetosphere, causing a brief positive Dst jump before the drop.
  - **Main Phase:** Southward IMF Bz transfers energy into the ring current; Dst drops sharply below `-50 nT` down to `Dst_min`.
  - **Recovery Phase:** Solar wind weakens and Dst rises gradually back toward `0 nT`.
- **ConvLSTM:** Combines CNN spatial feature extraction with LSTM time-series memory by using 2D convolutions inside LSTM gates instead of dense matrix multiplications.

---

## 3. 15 Viva Questions with Short Answers

1. **What is the main goal of this project?**
   To predict global ionospheric TEC maps one hour ahead during geomagnetic storms using ConvLSTM2D and evaluate accuracy across Quiet, Initial, Main, and Recovery phases.
2. **Why is predicting TEC important?**
   Ionospheric electrons delay GPS/GNSS signals; forecasting TEC helps correct positioning errors for aviation, marine navigation, and telecom satellites.
3. **Why choose ConvLSTM instead of a standard LSTM or CNN?**
   CNN ignores time history and standard LSTM flattens spatial grids. ConvLSTM keeps 2D spatial neighborhood structure while learning temporal changes.
4. **What are the 5 input channels at each time step?**
   Normalized TEC map plus normalized Dst, Kp, IMF Bz, and Solar Wind Speed broadcast across the `(lat, lon)` grid.
5. **Why broadcast 1D indices like Dst and Kp onto 2D grids?**
   ConvLSTM2D requires 2D spatial inputs per channel; broadcasting lets every grid cell combine global storm drivers with local TEC.
6. **Why is southward IMF Bz important for storms?**
   Negative (southward) Bz reconnects with Earth's northward magnetic field, allowing solar wind energy to enter the magnetosphere and trigger a storm.
7. **What is the Equatorial Ionization Anomaly (EIA)?**
   A double crest of high TEC around `+/-15 deg` magnetic latitude (covering India) caused by daytime upward plasma drift at the magnetic equator.
8. **Why split the dataset chronologically without shuffling?**
   Shuffling leaks adjacent storm hours from test into train, giving falsely optimistic accuracy on time-series data.
9. **Why fit `MinMaxScaler` only on the training set?**
   To prevent test-set min/max statistics from leaking into model normalization.
10. **What is the Persistence baseline?**
    Assuming the next hour's TEC map equals the last observed map (`y_pred(t) = y(t-1)`). Beating it proves the model learned real dynamics.
11. **Why use `return_sequences=True` in early ConvLSTM layers and `False` in the last?**
    Early layers pass all 12 time steps forward; the final layer outputs a single spatial representation for the next-hour map.
12. **Why use `linear` activation in the final Conv2D layer?**
    So strong test storms exceeding training maximums (`> 1.0` scaled) can be predicted without clipping.
13. **What do `EarlyStopping` and `ReduceLROnPlateau` do?**
    `EarlyStopping` halts training when validation loss stops improving to avoid overfitting; `ReduceLROnPlateau` lowers learning rate for finer convergence.
14. **Why evaluate metrics separately per storm phase?**
    Overall scores are dominated by Quiet hours; phase-wise scores verify storm-time performance during Main and Recovery phases.
15. **What does `BatchNormalization` do after each ConvLSTM layer?**
    It stabilizes activation distributions across mini-batches and speeds up training.

---

## 4. 5 Improvements for Future Work

1. **Multi-Step Forecasting (6-hr / 12-hr / 24-hr Ahead):** Sequence-to-sequence Encoder-Decoder ConvLSTM for longer-range storm alerts.
2. **Spatial & Temporal Attention Layers:** CBAM or Self-Attention to focus on the Equatorial Ionization Anomaly, auroral ovals, and storm onset hours.
3. **Multi-Storm Historical Training:** Train on 10–20 real storms from Solar Cycles 24–25 via authenticated NASA CDDIS IONEX archives.
4. **High-Resolution Regional Maps:** Train on Indian regional GNSS networks (`1 x 1 deg`) to capture localized equatorial plasma bubbles.
5. **Additional Solar Drivers & Physics-Informed Loss:** Add solar EUV proxy (`F10.7`), local time encodings, and higher loss weights on Main-phase hours.
