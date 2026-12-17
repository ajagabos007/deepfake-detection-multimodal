"""
Audio preprocessing for inference.

Author: Malik Alfred Lasisi
Project: Multimodal Deepfake Detection System
"""

import librosa
import numpy as np
import torch

from .config import (
    SAMPLE_RATE,
    MAX_LENGTH,
    MAX_SAMPLES,
)


def preprocess_audio(audio):
    """
    Preprocess an audio file for Wav2Vec2 inference.

    Parameters
    ----------
    audio : str | Path

    Returns
    -------
    torch.Tensor
        Shape:
            (1, MAX_SAMPLES)
    """

    # ----------------------------------------
    # Load audio
    # ----------------------------------------

    waveform, sr = librosa.load(
        audio,
        sr=SAMPLE_RATE,
        mono=True
    )

    # ----------------------------------------
    # Normalize
    # ----------------------------------------

    waveform = (
        waveform - np.mean(waveform)
    ) / (
        np.std(waveform) + 1e-6
    )

    # ----------------------------------------
    # Trim
    # ----------------------------------------

    if len(waveform) > MAX_SAMPLES:

        waveform = waveform[:MAX_SAMPLES]

    # ----------------------------------------
    # Pad
    # ----------------------------------------

    elif len(waveform) < MAX_SAMPLES:

        padding = np.zeros(
            MAX_SAMPLES - len(waveform),
            dtype=np.float32
        )

        waveform = np.concatenate(
            [
                waveform,
                padding
            ]
        )

    # ----------------------------------------
    # Convert to Tensor
    # ----------------------------------------

    waveform = torch.tensor(
        waveform,
        dtype=torch.float32
    )

    waveform = waveform.unsqueeze(0)

    return waveform