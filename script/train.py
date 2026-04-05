import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from tensorflow.keras.metrics import MeanIoU

# ---------------- Paths ----------------
IMAGE_DIR = r"D:/training program/images"
MASK_DIR = r"D:/training program/masks"
MODEL_PATH = r"D:/training program/models/crack_segmentation.h5"

IMG_SIZE = (128, 128)

# ---------------- Data Loader ----------------
def load_data(image_dir, mask_dir, img_size=IMG_SIZE):
    images, masks = [], []
    for filename in os.listdir(image_dir):
        img_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)

        if not os.path.exists(mask_path):
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            continue

        img = cv2.resize(img, img_size) / 255.0
        mask = cv2.resize(mask, img_size)
        mask = np.expand_dims(mask, axis=-1) / 255.0

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)

# ---------------- UNet Model ----------------
def build_unet(img_size=IMG_SIZE):
    inputs = Input((*img_size, 3))

    # Encoder
    c1 = Conv2D(16, (3, 3), activation="relu", padding="same")(inputs)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(32, (3, 3), activation="relu", padding="same")(p1)
    p2 = MaxPooling2D((2, 2))(c2)

    # Bottleneck
    b1 = Conv2D(64, (3, 3), activation="relu", padding="same")(p2)

    # Decoder
    u1 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding="same")(b1)
    u1 = concatenate([u1, c2])
    c3 = Conv2D(32, (3, 3), activation="relu", padding="same")(u1)

    u2 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding="same")(c3)
    u2 = concatenate([u2, c1])
    c4 = Conv2D(16, (3, 3), activation="relu", padding="same")(u2)

    outputs = Conv2D(1, (1, 1), activation="sigmoid")(c4)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(), loss="binary_crossentropy", metrics=["accuracy", MeanIoU(num_classes=2)])
    return model

# ---------------- Main ----------------
if __name__ == "__main__":
    print("📂 Loading dataset...")
    X, y = load_data(IMAGE_DIR, MASK_DIR)
    print(f"✅ Loaded {len(X)} images")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print("⚙️ Building model...")
    model = build_unet()

    print("🚀 Training...")
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=8)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print(f"✅ Model saved at {MODEL_PATH}")
