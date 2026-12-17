"""
Audio Deepfake Detection Model

Loads the fine-tuned Wav2Vec2 model for inference.

Author: Malik Alfred Lasisi
Project: Multimodal Deepfake Detection System
"""

import torch

from transformers import (
    Wav2Vec2ForSequenceClassification
)

from .config import (
    MODEL_PATH,
    DEVICE
)


# --------------------------------------------------
# Model Loader
# --------------------------------------------------

def load_model(
    model_path: str = MODEL_PATH,
    device: str = DEVICE
):
    """
    Load the fine-tuned Wav2Vec2 model.
    """

    print("\n==============================")
    print("LOADING AUDIO MODEL")
    print("==============================")

    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_path
    )

    model.to(device)

    model.eval()

    print("Audio model loaded successfully.")

    return model


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    model = load_model()

    print("\nModel Ready.")

    print(model.config.id2label)