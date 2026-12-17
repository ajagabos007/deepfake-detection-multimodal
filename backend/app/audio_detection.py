import os
import uuid
import shutil
import numpy as np
import librosa
import soundfile as sf

from pathlib import Path

import torch

from pydub import AudioSegment

from .config import logger, TEST_DATA_DIR



# ============================================================
# CHECK FFMPEG
# ============================================================

def check_ffmpeg():

    return shutil.which("ffmpeg") is not None



# ============================================================
# PREPROCESS AUDIO
# ============================================================

def preprocess_audio(
    audio_path,
    sample_rate=16000,
    max_length=4.0
):

    try:

        logger.info(
            f"Loading audio: {audio_path}"
        )


        # Load using librosa
        waveform, sr = librosa.load(

            audio_path,

            sr=sample_rate,

            mono=True

        )


        logger.info(
            f"Original audio loaded. Sample rate: {sr}, Samples: {len(waveform)}"
        )


        # Normalize

        waveform = waveform.astype(
            np.float32
        )


        waveform = (
            waveform - np.mean(waveform)
        ) / (
            np.std(waveform) + 1e-6
        )



        # Maximum samples (4 seconds)

        max_samples = int(
            sample_rate * max_length
        )



        # Trim

        if len(waveform) > max_samples:

            waveform = waveform[:max_samples]


        # Pad

        elif len(waveform) < max_samples:

            padding = np.zeros(

                max_samples - len(waveform),

                dtype=np.float32

            )

            waveform = np.concatenate(

                [
                    waveform,
                    padding
                ]

            )



        # Save processed wav

        filename = (
            f"converted_{uuid.uuid4().hex}.wav"
        )


        output_path = os.path.join(

            TEST_DATA_DIR,

            filename

        )


        sf.write(

            output_path,

            waveform,

            sample_rate

        )


        logger.info(
            f"Processed audio saved: {output_path}"
        )


        return waveform, output_path



    except Exception as e:


        logger.error(
            f"Audio preprocessing failed: {str(e)}"
        )

        raise




# ============================================================
# AUDIO PREDICTION
# ============================================================

def predict_audio(
    audio_path,
    model,
    processor
):


    try:


        waveform, saved_path = preprocess_audio(
            audio_path
        )



        # Wav2Vec2 Processor

        inputs = processor(

            waveform,

            sampling_rate=16000,

            return_tensors="pt",

            padding=True

        )



        model.eval()



        with torch.no_grad():


            outputs = model(
                **inputs
            )


            probabilities = torch.softmax(

                outputs.logits,

                dim=-1

            )


            predicted_label = torch.argmax(

                probabilities,

                dim=-1

            ).item()



            confidence = probabilities[

                0,

                predicted_label

            ].item()



        # Your training mapping

        class_name = (

            "Real"

            if predicted_label == 0

            else "Fake"

        )



        confidence_percent = (
            confidence * 100
        )



        logger.info(

            f"Prediction: {class_name}, "
            f"Confidence: {confidence_percent:.2f}%"

        )



        return {
            "prediction": class_name,
            "confidence": f"{confidence_percent:.2f}%",
            "processed_file": saved_path
        }



    except Exception as e:


        logger.error(
            f"Error in predict_audio: {str(e)}"
        )

        raise