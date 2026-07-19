import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# أسماء الفئات بنفس ترتيب التدريب
class_names = [
    "dew",
    "fogsmog",
    "frost",
    "glaze",
    "hail",
    "lightning",
    "rain",
    "rainbow",
    "rime",
    "sandstorm",
    "snow"
]

# تحميل النموذج
model = tf.keras.models.load_model("weather_model.keras")

# إعداد الصفحة
st.set_page_config(
    page_title="Weather Image Classification",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Weather Image Classification")
st.write("Upload a weather image to predict its class.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Predict"):

        resized_image = image.resize((224, 224))

        image_array = np.array(resized_image)

        image_array = image_array.astype("float32") / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)

        predicted_index = np.argmax(predictions[0])

        predicted_class = class_names[predicted_index]

        st.success(f"Prediction: {predicted_class}")
