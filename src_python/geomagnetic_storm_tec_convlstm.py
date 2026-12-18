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
