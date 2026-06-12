import numpy as np
import os
import pickle
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, top_k_accuracy_score
)

# ── Keras compat ──────────────────────────────────────────────────────────────
try:
    import keras
    from keras import layers, callbacks, regularizers
    from keras.datasets import mnist
except ImportError:
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, regularizers
    from tensorflow.keras.datasets import mnist

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_NAMES  = [str(i) for i in range(10)]
IMG_SIZE     = 28
NUM_CLASSES  = 10
MODEL_PATH   = "models/cnn_model.keras"
HISTORY_PATH = "models/history.pkl"

# ── Data ──────────────────────────────────────────────────────────────────────
def load_data():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    return X_train, y_train, X_test, y_test


def preprocess(X_train, y_train, X_test, y_test, augment=False):
    # Normalise + reshape to (N, 28, 28, 1)
    X_tr = X_train.astype("float32") / 255.0
    X_te = X_test.astype("float32")  / 255.0
    X_tr = X_tr[..., np.newaxis]
    X_te = X_te[..., np.newaxis]

    # One-hot
    y_tr = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_te = keras.utils.to_categorical(y_test,  NUM_CLASSES)

    return X_tr, y_tr, X_te, y_te


# ── Model ─────────────────────────────────────────────────────────────────────
def build_model(
    num_conv_blocks: int = 2,
    base_filters: int    = 32,
    kernel_size: int     = 3,
    use_batchnorm: bool  = True,
    dropout_conv: float  = 0.25,
    dropout_dense: float = 0.5,
    dense_units: int     = 128,
    learning_rate: float = 1e-3,
    l2_reg: float        = 0.0,
):
    reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = inputs

    filters = base_filters
    for block in range(num_conv_blocks):
        x = layers.Conv2D(filters, kernel_size, padding="same",
                          kernel_regularizer=reg)(x)
        if use_batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.Conv2D(filters, kernel_size, padding="same",
                          kernel_regularizer=reg)(x)
        if use_batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.MaxPooling2D(2)(x)
        if dropout_conv > 0:
            x = layers.Dropout(dropout_conv)(x)
        filters *= 2   # double filters per block

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu",
                     kernel_regularizer=reg)(x)
    if dropout_dense > 0:
        x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────
def get_callbacks(patience=10):
    cb_list = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=patience,
                                restore_best_weights=True, mode="max"),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=5, min_lr=1e-6),
    ]
    return cb_list


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test_cat, y_test_raw):
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    cm      = confusion_matrix(y_test_raw, y_pred)
    report  = classification_report(y_test_raw, y_pred,
                                    target_names=CLASS_NAMES, output_dict=True)
    top5    = top_k_accuracy_score(y_test_raw, y_prob, k=2)  # top-2 for 10 classes

    return {
        "loss": loss, "accuracy": acc, "top2_accuracy": top5,
        "confusion_matrix": cm, "report": report,
        "y_pred": y_pred, "y_prob": y_prob,
    }


# ── Persistence ───────────────────────────────────────────────────────────────
def save_artifacts(model, history):
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    with open(HISTORY_PATH, "wb") as f:
        pickle.dump(history.history, f)


def load_artifacts():
    try:
        model = keras.saving.load_model(MODEL_PATH)
    except AttributeError:
        model = keras.models.load_model(MODEL_PATH)
    with open(HISTORY_PATH, "rb") as f:
        hist = pickle.load(f)
    return model, hist


def artifacts_exist():
    return os.path.exists(MODEL_PATH) and os.path.exists(HISTORY_PATH)


# ── Image preprocessing for prediction ────────────────────────────────────────
def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """
    Accept a grayscale uint8 array of any size,
    resize to 28x28, normalise, and add batch + channel dims.
    """
    import cv2
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if img_array.ndim == 3 else img_array
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    # MNIST convention: white digit on black background
    if resized.mean() > 127:          # if image is mostly white, invert
        resized = 255 - resized
    normed = resized.astype("float32") / 255.0
    return normed[np.newaxis, ..., np.newaxis]  # (1, 28, 28, 1)
