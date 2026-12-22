import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(page_title="Weather Classifier", page_icon="🌤️", layout="centered")

st.title("🌤️ Weather Image Classifier")
st.write("Upload a weather image and the model will predict the weather condition.")

# Class names (in the exact order used during training)
CLASS_NAMES = ["cloudy", "foggy", "rainy", "snowy", "sunny"]
DISPLAY_LABELS = {
    "cloudy": "Cloudy ☁️",
    "foggy": "Foggy 🌫️",
    "rainy": "Rainy 🌧️",
    "snowy": "Snowy ❄️",
    "sunny": "Sunny ☀️",
}

# Load the trained model with caching
@st.cache_resource
def load_weather_model():
    return tf.keras.models.load_model("Weather.keras")

model = load_weather_model()

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image (JPG, PNG, WebP)", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image (resize to 160x160 and normalize to 0-1)
    img_resized = image.resize((160, 160))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # Make prediction
    predictions = model.predict(img_batch, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    # Display prediction result
    st.subheader(f"Prediction: {DISPLAY_LABELS[predicted_class]}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # Display probabilities for all 5 classes
    st.write("---")
    st.write("**Class Probabilities:**")
    prob_dict = {
        DISPLAY_LABELS[CLASS_NAMES[i]]: float(predictions[i])
        for i in range(len(CLASS_NAMES))
    }
    st.bar_chart(prob_dict)