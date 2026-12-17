"""
Configuration file for Audio Deepfake Detection

Author: Malik Alfred Lasisi
"""

import os
import torch


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = BASE_DIR

CLASSES_PATH = os.path.join(
    BASE_DIR,
    "classes.json"
)


# --------------------------------------------------
# Audio Settings
# --------------------------------------------------

SAMPLE_RATE = 16000

MAX_LENGTH = 4.0

MAX_SAMPLES = int(
    SAMPLE_RATE * MAX_LENGTH
)


# --------------------------------------------------
# Device
# --------------------------------------------------

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# --------------------------------------------------
# Labels
# --------------------------------------------------

REAL_CLASS = "Real"

FAKE_CLASS = "Fake"


# --------------------------------------------------
# Threshold
# --------------------------------------------------

THRESHOLD = 0.50