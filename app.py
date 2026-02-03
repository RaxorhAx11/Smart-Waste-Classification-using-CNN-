import os
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model


MODEL_PATH = "waste_model.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


@st.cache_resource
def load_trained_model():
    """Load the trained CNN model once and cache it."""
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found: {MODEL_PATH}. "
            "Please run train.py first to train and save the model."
        )
        return None
    return load_model(MODEL_PATH)


def preprocess_image(image_file):
    """
    Preprocess uploaded image for the CNN.
    - Load image (works with Streamlit UploadedFile)
    - Resize to 224x224 (same as training)
    - Convert to array and add batch dimension
    - Pixel values in [0, 255]; model's Rescaling layer normalizes to [0, 1]
    """
    img = Image.open(image_file).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32)

    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def main():
    st.set_page_config(page_title="Smart Waste Classification", page_icon="♻️", layout="centered")
    st.title("♻️ Smart Waste Classification")
    st.markdown("Upload an image to classify it into: **cardboard**, **glass**, **metal**, **paper**, **plastic**, or **trash**.")

    model = load_trained_model()
    if model is None:
        return

    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Show uploaded image
        st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

        if st.button("Classify"):
            with st.spinner("Classifying..."):
                # Preprocess same as in training (resize 224x224; model normalizes)
                img_array = preprocess_image(uploaded_file)
                # Predict
                predictions = model.predict(img_array, verbose=0)
                pred_probs = predictions[0]
                pred_class_idx = int(np.argmax(pred_probs))
                pred_class = CLASS_NAMES[pred_class_idx]
                confidence = float(pred_probs[pred_class_idx])

            st.success(f"**Predicted class: {pred_class.upper()}** (confidence: {confidence:.2%})")
            st.subheader("All class probabilities")
            for i, name in enumerate(CLASS_NAMES):
                p = pred_probs[i]
                st.progress(float(p), text=f"{name}: {p:.2%}")

    st.markdown("---")
    st.caption("Smart Waste Classification using CNN")


if __name__ == "__main__":
    main()
