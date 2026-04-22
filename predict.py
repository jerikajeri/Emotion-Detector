import numpy as np
import cv2
import tensorflow as tf
model = tf.keras.models.load_model("models/emotion_model.keras")

def load_labels():
    with open("labels.txt", "r") as f:
        labels = [line.strip() for line in f.readlines()]
    return labels
labels = load_labels()
def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    normalized = resized / 255.0
    final = normalized.reshape(1, 48, 48, 1)
    return final
def predict_emotion(img):
    processed_img = preprocess_image(img)
    prediction = model.predict(processed_img)
    index = np.argmax(prediction)
    confidence = float(prediction[0][index])
    emotion = labels[index]
    return emotion, confidence