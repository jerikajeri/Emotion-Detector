import os
import numpy as np
import cv2
import tensorflow as tf
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"
IMG_SIZE = 48
labels = sorted(os.listdir(TRAIN_DIR))

print("Labels:", labels)
def load_data(directory):
    images = []
    targets = []
    for label_index, label_name in enumerate(labels):
        folder_path = os.path.join(directory, label_name)
        if not os.path.isdir(folder_path):
            continue
        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            try:
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0
                images.append(img)
                targets.append(label_index)
            except Exception as e:
                continue
    images = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    targets = np.array(targets)
    return images, targets
print("Loading training data...")
X_train, y_train = load_data(TRAIN_DIR)
print("Loading testing data...")
X_test, y_test = load_data(TEST_DIR)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(labels), activation='softmax')
])
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()
print("Training started...")
model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_test, y_test),
    batch_size=32
)
os.makedirs("models", exist_ok=True)
model.save("models/emotion_model.keras")
print("✅ Model saved successfully!")