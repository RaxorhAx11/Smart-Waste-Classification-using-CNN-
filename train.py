"""
Smart Waste Classification - CNN Training Script
Loads dataset from dataset/garbage, builds a CNN, trains for 10 epochs, saves model.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import image_dataset_from_directory


# Configuration

DATA_DIR = "dataset/garbage"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2  # 80% train, 20% validation
SEED = 42
EPOCHS = 10
MODEL_SAVE_PATH = "waste_model.h5"


CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)


def load_dataset():
    """Load images from dataset/garbage using image_dataset_from_directory."""
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_DIR}\n"
            "Create folder structure: dataset/garbage/<class_name>/<images>\n"
            "Classes: cardboard, glass, metal, paper, plastic, trash"
        )

    # 80% of data
    train_ds = image_dataset_from_directory(
        DATA_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
    )

    # 20% of data)
    val_ds = image_dataset_from_directory(
        DATA_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
    )

    return train_ds, val_ds


def build_model():
    """
    Build CNN for 6-class waste classification.
    Layers: Rescaling -> Conv2D -> MaxPooling2D (repeated) -> Flatten -> Dense -> Softmax.
    """
    model = keras.Sequential([
        
        layers.Rescaling(1.0 / 255.0, input_shape=(224, 224, 3)),

        
        
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),  

       
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

      
        layers.Flatten(),

        
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),  

        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, save_path="training_history.png"):
    """Plot training and validation accuracy (and loss) and save figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy plot
    axes[0].plot(history.history["accuracy"], label="Training Accuracy", color="blue")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy", color="orange")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Training and Validation Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss plot
    axes[1].plot(history.history["loss"], label="Training Loss", color="blue")
    axes[1].plot(history.history["val_loss"], label="Validation Loss", color="orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Training and Validation Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


def main():
    print("Smart Waste Classification - Training")
    print("=" * 50)

    # Load dataset (normalization is done inside the model via Rescaling layer)
    train_ds, val_ds = load_dataset()
    print(f"Train batches: {len(train_ds)}, Validation batches: {len(val_ds)}")

    # Build and train
    model = build_model()
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )

    # Save model
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved as {MODEL_SAVE_PATH}")

    # Plot and save training curves
    plot_history(history)
    print("Training complete.")


if __name__ == "__main__":
    main()
