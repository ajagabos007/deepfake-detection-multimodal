"""
Inference module for Audio Deepfake Detection.

Author: Malik Alfred Lasisi
Project: Multimodal Deepfake Detection System
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from .config import (
    DEVICE,
    THRESHOLD,
    REAL_CLASS,
    FAKE_CLASS,
)

from .model import load_model
from .preprocessing import preprocess_audio


# --------------------------------------------------
# Load model once
# --------------------------------------------------

model = load_model()

model.eval()


# --------------------------------------------------
# Prediction Function
# --------------------------------------------------

def predict_audio(audio):
    """
    Predict whether an audio clip is Real or Fake.

    Parameters
    ----------
    audio : str | Path

    Returns
    -------
    dict
    """

    # ---------------------------------
    # Preprocess
    # ---------------------------------

    waveform = preprocess_audio(audio)

    waveform = waveform.to(DEVICE)

    # ---------------------------------
    # Inference
    # ---------------------------------

    with torch.no_grad():

        outputs = model(
            waveform
        )

        logits = outputs.logits

        probabilities = F.softmax(
            logits,
            dim=1
        )

        predicted_label = logits.argmax(
            dim=-1
        ).item()

        confidence = probabilities[
            0,
            predicted_label
        ].item()

        real_probability = probabilities[
            0,
            0
        ].item()

        fake_probability = probabilities[
            0,
            1
        ].item()

    # ---------------------------------
    # Debug Output
    # ---------------------------------

    print("\n============================")
    print("MODEL OUTPUT")
    print("============================")

    print(
        "Logits:",
        logits.cpu().numpy()
    )

    print(
        "Predicted Label:",
        predicted_label
    )

    print(
        "Real Probability:",
        real_probability
    )

    print(
        "Fake Probability:",
        fake_probability
    )

    print("============================")

    # ---------------------------------
    # Classification
    # ---------------------------------

    if predicted_label == 0:

        prediction = REAL_CLASS

    else:

        prediction = FAKE_CLASS

    result = {

        "prediction":
            prediction,

        "confidence":
            round(
                confidence * 100,
                2
            ),

        "real_probability":
            round(
                real_probability,
                6
            ),

        "fake_probability":
            round(
                fake_probability,
                6
            ),

        "threshold":
            THRESHOLD

    }

    print(
        "Prediction Result :",
        result
    )

    return result