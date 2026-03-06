import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import config

np.random.seed(42)
tf.random.set_seed(42)
GENERATOR_SEED = 42


def setup_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Using GPU: {[gpu.name for gpu in gpus]}")
        except RuntimeError as e:
            print(f"GPU config warning: {e}")
    else:
        print("No GPU found. Training will use CPU (slower).")


def validate_processed_data():
    errors = []
    for split in ("train", "val", "test"):
        split_dir = os.path.join(config.PROCESSED_DATA_DIR, split)
        if not os.path.isdir(split_dir):
            errors.append(f"Missing directory: {split_dir}")
            continue
        class_dirs = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        if not class_dirs:
            errors.append(f"No class subdirectories in {split_dir}")
            continue
        total = sum(
            sum(1 for f in os.listdir(os.path.join(split_dir, c)) if f.lower().endswith((".png", ".jpg", ".jpeg")))
            for c in class_dirs
        )
        if total == 0:
            errors.append(f"No images in {split_dir}")
        else:
            print(f"  {split}: {total} images in {len(class_dirs)} classes")
    if errors:
        raise FileNotFoundError(
            "Processed data validation failed:\n  " + "\n  ".join(errors)
            + "\nRun preprocessing.py first and ensure data/processed/train, val, test exist."
        )
    print("Processed data validation OK.")


def create_data_generators():
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=5,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,
        fill_mode="nearest",
    )
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    train_gen = train_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, "train"),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=GENERATOR_SEED,
    )
    val_gen = val_test_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, "val"),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    test_gen = val_test_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, "test"),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen, test_gen


def build_model(num_classes):
    base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(*config.IMAGE_SIZE, 3))
    base_model.trainable = False
    inputs = keras.Input(shape=(*config.IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def train_model():
    print("Building and training EfficientNet-B0 classifier...")
    print("=" * 50)
    print("\nValidating processed data...")
    validate_processed_data()
    train_gen, val_gen, test_gen = create_data_generators()
    num_classes = len(train_gen.class_indices)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Class indices: {train_gen.class_indices}")
    model, base_model = build_model(num_classes)
    print("\nModel summary:")
    model.summary()

    callbacks_list = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=config.EARLY_STOPPING_PATIENCE, restore_best_weights=True, mode="max", verbose=1),
        callbacks.ModelCheckpoint(os.path.join(config.MODELS_DIR, "efficientnet_b0_best.h5"), monitor="val_accuracy", save_best_only=True, mode="max", verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]
    epochs_phase1 = 5 if getattr(config, "FAST_TRAIN", False) else config.EPOCHS
    epochs_phase2 = getattr(config, "EPOCHS_PHASE2", config.EPOCHS // 2)
    if getattr(config, "FAST_TRAIN", False):
        epochs_phase2 = min(3, epochs_phase2)
        print("FAST_TRAIN=True: using fewer epochs for quicker run.")

    print("\nPhase 1: Training with frozen base model...")
    history1 = model.fit(train_gen, epochs=epochs_phase1, validation_data=val_gen, callbacks=callbacks_list, verbose=1)

    print("\nPhase 2: Fine-tuning (unfreezing top layers)...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE / 10), loss="categorical_crossentropy", metrics=["accuracy"])
    history2 = model.fit(train_gen, epochs=epochs_phase2, validation_data=val_gen, callbacks=callbacks_list, verbose=1)

    model.save(os.path.join(config.MODELS_DIR, "efficientnet_b0_final.h5"))
    print(f"\nModel saved to: {os.path.join(config.MODELS_DIR, 'efficientnet_b0_final.h5')}")

    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    test_gen.reset()
    y_pred = model.predict(test_gen, verbose=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = test_gen.classes
    accuracy = accuracy_score(y_true, y_pred_classes)
    macro_f1 = f1_score(y_true, y_pred_classes, average="macro")
    print(f"\nTest Metrics:\n  Top-1 Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n  Macro F1-Score: {macro_f1:.4f}")

    cm = confusion_matrix(y_true, y_pred_classes)
    results = {"test_accuracy": float(accuracy), "test_macro_f1": float(macro_f1), "class_indices": train_gen.class_indices}
    with open(os.path.join(config.RESULTS_DIR, "cnn_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    class_names = list(train_gen.class_indices.keys())
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix - EfficientNet-B0")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "confusion_matrix_cnn.png"), dpi=300)
    print(f"Confusion matrix saved to: {os.path.join(config.RESULTS_DIR, 'confusion_matrix_cnn.png')}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history1.history["accuracy"], label="Train (Phase 1)")
    plt.plot(history1.history["val_accuracy"], label="Val (Phase 1)")
    plt.plot([x + len(history1.history["accuracy"]) for x in range(len(history2.history["accuracy"]))], history2.history["accuracy"], label="Train (Phase 2)")
    plt.plot([x + len(history1.history["val_accuracy"]) for x in range(len(history2.history["val_accuracy"]))], history2.history["val_accuracy"], label="Val (Phase 2)")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history1.history["loss"], label="Train (Phase 1)")
    plt.plot(history1.history["val_loss"], label="Val (Phase 1)")
    plt.plot([x + len(history1.history["loss"]) for x in range(len(history2.history["loss"]))], history2.history["loss"], label="Train (Phase 2)")
    plt.plot([x + len(history1.history["val_loss"]) for x in range(len(history2.history["val_loss"]))], history2.history["val_loss"], label="Val (Phase 2)")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "training_history.png"), dpi=300)
    print(f"Training history saved to: {os.path.join(config.RESULTS_DIR, 'training_history.png')}")
    return model, test_gen, y_pred, y_true


if __name__ == "__main__":
    print(f"TensorFlow version: {tf.__version__}")
    setup_gpu()
    model, test_gen, y_pred, y_true = train_model()
