import os
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(current_dir)
    model_path = os.path.join(base_dir, "models", "emotion_model.keras")
    
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}")
        return None
    return tf.keras.models.load_model(model_path)

model = load_model()
if model is None:
    st.stop()
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_dir = os.path.join(base_dir, "dataset", "train")

emotion_labels = sorted([folder for folder in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, folder))])
print("Labels used in app:", emotion_labels)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_image(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_img = gray[y:y+h, x:x+w]
    else:
        face_img = gray
    face_img = cv2.resize(face_img, (48, 48))
    face_img = face_img / 255.0
    face_input = np.expand_dims(face_img, axis=0)  # batch
    face_input = np.expand_dims(face_input, axis=-1)  # channel
    return face_input
def predict_emotion(img_array, model):
    processed_img = preprocess_image(img_array)
    predictions = model.predict(processed_img)
    emotion_index = np.argmax(predictions)
    confidence = float(np.max(predictions))
    emotion = emotion_labels[emotion_index]
    return emotion, confidence
st.title("😊 Emotion Detector")
st.write("Upload a face image and the model will predict the emotion.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_column_width=True)
    img_array = np.array(image)
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    if st.button("Detect Emotion"):
        emotion, confidence = predict_emotion(img_array, model)
        st.success(f"Predicted Emotion: {emotion}")
        st.info(f"Confidence Score: {confidence:.2f}")