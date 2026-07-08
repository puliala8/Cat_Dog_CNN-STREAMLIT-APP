import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load model
model = load_model("final_cnn_model.h5")

# Title
st.title("🐱🐶 Cat and Dog Image Classifier")
st.write("Upload an image to check whether it is a Cat or Dog.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    img = image.load_img(uploaded_file, target_size=(224, 224))
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    st.write("Raw Prediction:", prediction)

    confidence = float(prediction[0][0])
    st.write("Confidence:", confidence)

    if confidence > 0.5:
        st.success("🐶 Dog")
    else:
        st.success("🐱 Cat")