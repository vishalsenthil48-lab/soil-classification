import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load model once
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("soil_classifier_model.h5")

model = load_model()

# Must match your Soil-Dataset folder names, alphabetically sorted
class_names = ['Alluvial soil','Black soil','Cinder soil','Clay soil','Laterite soil','Peat soil','Red soil','Yellow soil']  # update with your real class names

st.title("🌱 Soil Classification")
st.write("Upload a soil image to predict its type.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index] * 100

    st.success(f"Predicted Soil Type: **{class_names[predicted_index]}**")
    st.info(f"Confidence: {confidence:.2f}%")