"""
train.py

Trains the emotion CNN on the preprocessed FER2013 splits, with light data
augmentation, early stopping, learning-rate reduction on plateau, and the
best checkpoint saved to models/. Plots training curves at the end.
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from model import build_emotion_cnn

BATCH_SIZE = 64
EPOCHS = 60


def load_splits(path="../data/fer2013_splits.npz"):
    data = np.load(path)
    return (
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
    )


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_splits()

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    datagen.fit(X_train)

    model = build_emotion_cnn()
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
        ModelCheckpoint("../models/emotion_cnn_best.h5", monitor="val_accuracy", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\nTest accuracy: {test_acc:.4f}  Test loss: {test_loss:.4f}")

    model.save("../models/emotion_cnn_final.h5")

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("../outputs/training_curves.png", dpi=150)
    print("Saved training curves to outputs/training_curves.png")


if __name__ == "__main__":
    main()
