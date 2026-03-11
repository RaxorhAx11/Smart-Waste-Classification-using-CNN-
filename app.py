import os
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model


MODEL_PATH = "waste_model.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
BIN_COLORS = {
    "paper": ("Blue dustbin", "#1E88E5"),
    "plastic": ("Yellow dustbin", "#FBC02D"),
    "glass": ("Green dustbin", "#43A047"),
    "metal": ("Gray dustbin", "#757575"),
    "cardboard": ("Blue dustbin", "#1E88E5"),
    "trash": ("Black dustbin", "#212121"),
}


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


def predict_image(model, image_file):
    """
    Run model prediction for a given image file.
    Returns predicted class name, confidence, and per-class probabilities.
    """
    img_array = preprocess_image(image_file)
    predictions = model.predict(img_array, verbose=0)
    pred_probs = predictions[0]
    pred_class_idx = int(np.argmax(pred_probs))
    pred_class = CLASS_NAMES[pred_class_idx]
    confidence = float(pred_probs[pred_class_idx])
    return pred_class, confidence, pred_probs


def main():
    st.set_page_config(
        page_title="Smart Waste Classification",
        page_icon="♻️",
        layout="centered",
    )
    st.title("♻️ Smart Waste Classification")
    st.markdown(
        "Classify waste into **cardboard**, **glass**, **metal**, **paper**, **plastic**, or **trash** "
        "using an uploaded image or your camera."
    )

    model = load_trained_model()
    if model is None:
        return

    input_method = st.radio(
        "Choose Input Method",
        ("Upload Image", "Scan from Camera"),
        index=0,
    )

    image_file = None
    if input_method == "Upload Image":
        image_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
        )
    else:
        image_file = st.camera_input("Scan waste using your camera")

    if image_file is not None:
        st.image(image_file, caption="Selected image", use_container_width=True)

        if st.button("Classify", key="classify_button"):
            with st.spinner("Classifying..."):
                pred_class, confidence, pred_probs = predict_image(model, image_file)

            st.success(
                f"**Predicted class: {pred_class.upper()}** "
                f"(confidence: {confidence:.2%})"
            )
            st.subheader("All class probabilities")
            for i, name in enumerate(CLASS_NAMES):
                p = pred_probs[i]
                st.progress(float(p), text=f"{name}: {p:.2%}")

            st.markdown("### Smart Dustbin Recommendation")
            bin_label, bin_color = BIN_COLORS.get(
                pred_class.lower(), ("Default dustbin", "#607D8B")
            )

            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown(f"**Recommended dustbin color:** {bin_label}")
                st.markdown(
                    "<span style='font-size: 0.9rem;'>The system matches the detected waste type with a dedicated smart dustbin for efficient recycling.</span>",
                    unsafe_allow_html=True,
                )
            with col2:
                bin_html = f"""
                <div style="display:flex;flex-direction:column;align-items:center;gap:0.5rem;">
                  <div style="
                    width:120px;
                    height:160px;
                    background:{bin_color};
                    border-radius:10px 10px 18px 18px;
                    box-shadow:0 6px 14px rgba(0,0,0,0.35);
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    color:white;
                    font-weight:600;
                    font-size:1rem;
                  ">
                    {bin_label}
                  </div>
                  <div style="
                    width:90px;
                    height:12px;
                    background:#424242;
                    border-radius:0 0 12px 12px;
                    margin-top:4px;
                  "></div>
                </div>
                """
                st.markdown(bin_html, unsafe_allow_html=True)

            st.markdown("**Smart IoT Dustbin Activated**")
            st.markdown(
                "When the system scans an object, the AI model classifies the waste type. "
                "Based on the classification result, the corresponding smart dustbin automatically opens using IoT technology."
            )

            animation_html = f"""
            <style>
            @keyframes openLid {{
              0% {{ transform: rotate(0deg); }}
              40% {{ transform: rotate(-45deg); }}
              60% {{ transform: rotate(-45deg); }}
              100% {{ transform: rotate(0deg); }}
            }}
            .dustbin-gate-wrapper {{
              display:flex;
              justify-content:center;
              margin-top:1.2rem;
            }}
            .dustbin-gate {{
              display:flex;
              flex-direction:column;
              align-items:center;
              gap:0.3rem;
            }}
            .dustbin-gate-lid {{
              width:140px;
              height:18px;
              background:#424242;
              border-radius:18px 18px 4px 4px;
              transform-origin:left center;
              animation: openLid 2s ease-in-out infinite;
              box-shadow:0 4px 10px rgba(0,0,0,0.25);
            }}
            .dustbin-gate-body {{
              width:120px;
              height:140px;
              background:{bin_color};
              border-radius:10px 10px 18px 18px;
              box-shadow:0 6px 14px rgba(0,0,0,0.35);
            }}
            </style>
            <div class="dustbin-gate-wrapper">
              <div class="dustbin-gate">
                <div class="dustbin-gate-lid"></div>
                <div class="dustbin-gate-body"></div>
              </div>
            </div>
            """
            st.markdown(animation_html, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Smart Waste Classification using CNN")


if __name__ == "__main__":
    main()
