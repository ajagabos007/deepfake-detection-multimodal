"""
Face detection helper.
"""

import cv2

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

def detect_faces(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    crops = []

    for (x,y,w,h) in faces:

        crops.append(
            frame[y:y+h,x:x+w]
        )

    return crops
