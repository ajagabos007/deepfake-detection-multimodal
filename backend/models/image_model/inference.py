"""
Inference module for Image Deepfake Detection
"""


from pathlib import Path

from PIL import Image

import torch


from .config import (
    MODEL_PATH,
    DEVICE,
    THRESHOLD,
    REAL_CLASS,
    FAKE_CLASS
)


from .model import load_model

from .preprocessing import preprocess_image





# ------------------------------
# Load model once
# ------------------------------

model = load_model(
    MODEL_PATH,
    DEVICE
)


model.eval()





# ------------------------------
# Prediction Function
# ------------------------------


def predict_image(image):


    """
    Predict whether an image is Real or Fake.

    Returns:
        prediction
        confidence
        probabilities
    """



    # --------------------------
    # Load image
    # --------------------------

    if isinstance(
        image,
        (str, Path)
    ):

        image = Image.open(
            image
        )



    image = image.convert(
        "RGB"
    )




    # --------------------------
    # Preprocess
    # --------------------------

    tensor = preprocess_image(
        image
    )


    tensor = tensor.to(
        DEVICE
    )




    # --------------------------
    # Inference
    # --------------------------

    with torch.no_grad():


        logits = model(
            tensor
        )



        logits = logits.squeeze()



        fake_probability = torch.sigmoid(
            logits
        ).item()



        real_probability = (
            1 - fake_probability
        )




    # --------------------------
    # Debug Output
    # --------------------------

    print("\n============================")
    print("MODEL OUTPUT")
    print("============================")

    print(
        "Logit:",
        logits.item()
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




    # --------------------------
    # Classification
    # --------------------------

    if fake_probability >= THRESHOLD:


        prediction = FAKE_CLASS


        confidence = fake_probability



    else:


        prediction = REAL_CLASS


        confidence = real_probability





    return {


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