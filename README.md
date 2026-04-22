Emotion Detection using Machine Learning

This project is used to detect human emotions from facial images using a deep learning model.

Steps to Run the Project:

1. Place the dataset inside:
   dataset/train
   dataset/test

2. Train the model:
   python src/train.py

3. Run the web application:
   streamlit run app/app.py

Model file not included due to size.

Download model here: <[Google Drive link](https://drive.google.com/file/d/13TzKfGsVpxIn7T8nwTct1fxnwy7kAPWI/view?usp=drive_link)>

After downloading, place the file in the project folder before running the code.

Features:

- Upload image from your system
- Detect emotion from face
- Simple and easy-to-use interface
- CNN-based deep learning model

Emotions Detected:

Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

Tech Stack:

- Python
- TensorFlow/Keras
- OpenCV
- Streamlit

Note:

- Image should contain a clear human face
- Best results for front-facing images
- Blurry or unclear images may give incorrect results
