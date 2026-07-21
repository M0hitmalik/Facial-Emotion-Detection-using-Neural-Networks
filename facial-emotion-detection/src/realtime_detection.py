"""
realtime_detection.py

Opens the default webcam, detects faces with OpenCV's Haar Cascade
classifier, crops and preprocesses each face, runs it through the trained
emotion CNN, and overlays the predicted emotion + confidence on the video
feed in real time. Press 'q' to quit.
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from preprocess import EMOTIONS, IMG_SIZE

MODEL_PATH = "../models/emotion_cnn_best.h5"


def main():
    model = load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check your camera permissions/index.")

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            face_input = face_resized.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

            preds = model.predict(face_input, verbose=0)[0]
            emotion_idx = int(np.argmax(preds))
            confidence = float(preds[emotion_idx])
            label = f"{EMOTIONS[emotion_idx]} ({confidence * 100:.0f}%)"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Facial Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
