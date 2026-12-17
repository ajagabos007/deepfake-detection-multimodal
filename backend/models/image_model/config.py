"""
Configuration file for Image Deepfake Detection

Author: Malik Alfred Lasisi
"""

import os
import torch


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_model.pth")

CLASSES_PATH = os.path.join(BASE_DIR, "classes.json")


# --------------------------------------------------
# Image Settings
# --------------------------------------------------

IMAGE_SIZE = 224

CHANNELS = 3


# --------------------------------------------------
# Model Settings
# --------------------------------------------------

MODEL_NAME = "tf_efficientnetv2_l"

NUM_CLASSES = 1

DROPOUT = 0.30

THRESHOLD = 0.50


# --------------------------------------------------
# Device
# --------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------
# Labels
# --------------------------------------------------

REAL_CLASS = "Real"

FAKE_CLASS = "Fake"