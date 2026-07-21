"""
evaluate.py

Loads the trained model and the held-out test split, prints a full
classification report, and saves a confusion matrix heatmap.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import EMOTIONS


def main():
    data = np.load("../data/fer2013_splits.npz")
    X_test, y_test = data["X_test"], data["y_test"]

    model = load_model("../models/emotion_cnn_best.h5")

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print(classification_report(y_test, y_pred, target_names=EMOTIONS))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title("Confusion Matrix — Facial Emotion Detection")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("../outputs/confusion_matrix.png", dpi=150)
    print("Saved confusion matrix to outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
