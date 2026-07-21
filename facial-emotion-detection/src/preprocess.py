"""
preprocess.py

Loads the FER2013 dataset (fer2013.csv, downloaded separately from Kaggle —
see README) and converts it into normalized numpy arrays ready for training:
48x48 grayscale face images and one-hot encoded emotion labels.

FER2013 label mapping:
0 = Angry, 1 = Disgust, 2 = Fear, 3 = Happy, 4 = Sad, 5 = Surprise, 6 = Neutral
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
IMG_SIZE = 48


def load_fer2013(csv_path="data/fer2013.csv"):
    df = pd.read_csv(csv_path)

    pixels = df["pixels"].apply(lambda p: np.array(p.split(), dtype="float32"))
    X = np.stack(pixels.values)
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0  # normalize to [0, 1]

    y = df["emotion"].values

    return X, y


def build_splits(csv_path="data/fer2013.csv", test_size=0.15, val_size=0.15, seed=42):
    X, y = load_fer2013(csv_path)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=seed, stratify=y
    )
    relative_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - relative_val), random_state=seed, stratify=y_temp
    )

    print(f"Train: {X_train.shape[0]}  Val: {X_val.shape[0]}  Test: {X_test.shape[0]}")

    np.savez_compressed(
        "data/fer2013_splits.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )
    print("Saved processed splits to data/fer2013_splits.npz")


if __name__ == "__main__":
    build_splits()
