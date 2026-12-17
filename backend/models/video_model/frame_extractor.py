"""
Extract frames from a video.
"""

import cv2

def extract_frames(video_path, frame_skip=10):

    cap = cv2.VideoCapture(video_path)

    frames = []

    index = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        if index % frame_skip == 0:
            frames.append(frame)

        index += 1

    cap.release()

    return frames
