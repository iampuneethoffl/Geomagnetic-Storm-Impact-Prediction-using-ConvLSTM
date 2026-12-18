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
