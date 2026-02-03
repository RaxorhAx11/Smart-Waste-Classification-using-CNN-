# Smart Waste Classification using Convolutional Neural Network (CNN)

Project that classifies waste images into six categories using a CNN built with TensorFlow/Keras and a simple Streamlit web app for inference.

---

## Project Overview

This project trains a Convolutional Neural Network to classify images of waste into:

- **cardboard**
- **glass**
- **metal**
- **paper**
- **plastic**
- **trash**

Images are resized to 224×224, and the model is trained on a local dataset. After training, you can upload new images in a Streamlit app to get the predicted waste category.

---

## Dataset Description

- **Source:** Place your own images in the `dataset/garbage` folder (see structure below).
- **Categories:** 6 classes — cardboard, glass, metal, paper, plastic, trash.
- **Image size:** All images are resized to **224×224** pixels during loading.
- **Split:** 80% for training and 20% for validation (handled automatically by `image_dataset_from_directory`).

### Required Folder Structure

Create the following structure and put images in the correct class folders:

```
dataset/
  garbage/
    cardboard/   (put cardboard images here)
    glass/       (put glass images here)
    metal/       (put metal images here)
    paper/       (put paper images here)
    plastic/     (put plastic images here)
    trash/       (put trash images here)
```

You can use any public waste image dataset (e.g. “Garbage Classification” dataset) and arrange the images into these six folders. The project does **not** depend on Kaggle; it only needs this local folder structure.

---

## Technologies Used

- **Python** — Main language
- **TensorFlow / Keras** — Building and training the CNN
- **NumPy** — Array operations
- **Matplotlib** — Plotting training/validation accuracy and loss
- **Streamlit** — Web app for uploading images and showing predictions
- **Pillow** — Image handling (used by Keras and Streamlit)

---

## How to Run the Project

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

- Create `dataset/garbage` and the six subfolders: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.
- Place images for each class in the corresponding folder.

### 4. Train the model

```bash
python train.py
```

- This loads data from `dataset/garbage`, trains the CNN for 10 epochs, saves the model as **waste_model.h5**, and saves a plot **training_history.png** (accuracy and loss curves).

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

- Open the URL shown in the terminal (usually http://localhost:8501).
- Upload an image and click **Classify** to see the predicted waste category and confidence.

---

## Sample Output

**Training (train.py):**

- Console output with epoch-wise loss and accuracy.
- `waste_model.h5` — saved model file.
- `training_history.png` — plot of training and validation accuracy and loss.

**Streamlit app (app.py):**

- Uploaded image is shown.
- Predicted class is displayed (e.g. **PLASTIC** with a confidence percentage).
- A list or bar of probabilities for all six classes is shown.

---

## Project Structure

```
Smart Waste Classification using (CNN)/
  app.py              # Streamlit app for inference
  train.py            # CNN training script
  requirements.txt    # Python dependencies
  README.md           # This file
  project_report.md   # Academic project report
  dataset/
    garbage/          # Dataset root (with 6 class subfolders)
  waste_model.h5      # Created after running train.py
  training_history.png # Created after training
```

---

## Notes

- Ensure you have enough images per class for reasonable training (e.g. at least a few dozen per class).
- Training time depends on dataset size and your hardware.
- The app expects `waste_model.h5` in the project root; run `train.py` first.
