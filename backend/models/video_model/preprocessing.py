"""
Video preprocessing pipeline.
"""

import cv2

def preprocess_frame(frame):
    """
    Resize and normalize a frame.
    """
    frame = cv2.resize(frame, (224,224))
    frame = frame.astype("float32") / 255.0
    return frame
