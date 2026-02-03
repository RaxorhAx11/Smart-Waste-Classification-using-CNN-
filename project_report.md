# Project Report: Smart Waste Classification using Convolutional Neural Network (CNN)

---

## Abstract

Waste sorting is important for recycling and the environment. This project presents a Smart Waste Classification system that uses a Convolutional Neural Network (CNN) to classify images of waste into six categories: cardboard, glass, metal, paper, plastic, and trash. The model is built with TensorFlow/Keras and trained on images loaded from a local dataset folder. A simple web application using Streamlit allows users to upload an image and see the predicted waste category. The project is suitable as a semester or college-level assignment and can be run fully on a local machine without depending on cloud or Kaggle.

---

## Introduction

Recycling reduces the use of raw materials and helps protect the environment. Correct sorting of waste is the first step in the recycling process. Manual sorting is slow and can be inconsistent. An automated system that can recognise the type of waste from a photo can support better sorting and recycling.

Deep learning, and in particular Convolutional Neural Networks (CNNs), have shown strong performance in image classification. This project applies a CNN to the problem of waste image classification. The system is implemented in Python using TensorFlow/Keras and is designed to be easy to understand and run for educational purposes.

---

## Problem Statement

Manual waste sorting is time-consuming and error-prone. There is a need for a simple, automated way to classify waste from images so that:

- Users or workers can quickly identify the waste type.
- The process can be integrated into recycling workflows or educational tools.
- The solution can be run locally without complex infrastructure.

The project addresses this by building a CNN that takes a waste image as input and outputs one of six classes: cardboard, glass, metal, paper, plastic, or trash.

---

## Objectives

1. **Dataset:** Load waste images from a local folder (`dataset/garbage`) with six class subfolders, resize images to 224×224, and use an 80/20 train–validation split.
2. **Model:** Build a CNN using Conv2D, MaxPooling2D, Flatten, Dense, ReLU activation, and Softmax output for 6 classes.
3. **Training:** Train the model for 10 epochs, plot training and validation accuracy (and loss), and save the trained model as `waste_model.h5`.
4. **Application:** Provide a Streamlit app where users can upload an image, preprocess it in the same way as in training, and see the predicted waste category clearly.
5. **Documentation:** Provide a README and a project report so that the project can be understood and submitted as a semester project.

---

## Dataset Description

- **Location:** Images are stored in `dataset/garbage` with one subfolder per class.
- **Classes:** cardboard, glass, metal, paper, plastic, trash (6 classes).
- **Loading:** TensorFlow’s `image_dataset_from_directory` is used to load images, infer labels from folder names, and resize all images to **224×224** pixels.
- **Split:** 80% of the data is used for training and 20% for validation, with a fixed seed for reproducibility.
- **Normalisation:** Pixel values are normalised from [0, 255] to [0, 1] using a Rescaling layer in the model. The project is designed to work with any locally arranged waste image dataset and does not depend on Kaggle or other external platforms.

---

## CNN Architecture

The model is a sequential CNN with the following layers:

1. **Rescaling:** Converts pixel values from [0, 255] to [0, 1].
2. **Convolutional blocks (4 blocks):**
   - **Conv2D:** 3×3 filters with ReLU activation. These layers learn local features such as edges and textures.
   - **MaxPooling2D:** 2×2 pooling to reduce spatial size and keep the most important features.
   - The number of filters increases over blocks (e.g. 32, 64, 128, 128) to learn more complex patterns.
3. **Flatten:** Converts the 2D feature maps into a 1D vector for the fully connected part.
4. **Dense:** A fully connected layer with 256 units and ReLU activation.
5. **Dropout:** Reduces overfitting by randomly dropping some units during training.
6. **Output:** Dense layer with 6 units and **Softmax** activation to output a probability for each of the six waste classes.

The model is compiled with the Adam optimizer and categorical cross-entropy loss, and is evaluated using accuracy.

---

## Implementation Details

- **Language and libraries:** Python, TensorFlow/Keras, NumPy, Matplotlib, Streamlit, Pillow.
- **Training script (`train.py`):**
  - Loads dataset from `dataset/garbage` with `image_dataset_from_directory`.
  - Builds the CNN with the layers described above.
  - Trains for 10 epochs and saves the model as `waste_model.h5`.
  - Plots training and validation accuracy and loss and saves the figure (e.g. `training_history.png`).
- **Streamlit app (`app.py`):**
  - Loads the saved model once (cached).
  - Allows the user to upload an image (e.g. JPG, PNG).
  - Preprocesses the image: resize to 224×224, convert to array, add batch dimension. Pixel values are in [0, 255]; the saved model includes a Rescaling layer, so no extra normalisation is applied in the app.
  - Runs prediction and displays the predicted class and confidence, and optionally the probabilities for all six classes.
- **Code style:** Code is kept simple, with short comments explaining the main steps and CNN layers, so that beginners can follow the flow.

---

## Results

- **Training:** After running `train.py`, the user obtains:
  - A saved model file (`waste_model.h5`).
  - A plot of training and validation accuracy and loss over 10 epochs.
- **Application:** In the Streamlit app, the user can upload a waste image and receive:
  - The predicted waste category (e.g. “PLASTIC”).
  - A confidence value (e.g. 85%).
  - Probabilities for all six classes.

Actual accuracy values depend on the dataset size and quality. For a small dataset, some overfitting may appear; for a larger and balanced dataset, better validation accuracy can be expected.

---

## Conclusion

This project implements a Smart Waste Classification system using a CNN. It loads waste images from a local folder, trains a CNN with Conv2D, MaxPooling2D, Flatten, Dense, ReLU, and Softmax, and provides a Streamlit app for classifying new images. The project meets the stated objectives: local dataset usage, 224×224 resizing, 80/20 split, clear architecture, 10-epoch training, saved model, and a simple web interface. It is suitable as a semester or college project and runs entirely on a local machine.

---

## Future Scope

- **Larger dataset:** Use a larger and more diverse waste image dataset to improve accuracy and robustness.
- **Data augmentation:** Add rotation, flipping, and brightness changes during training to improve generalisation.
- **Transfer learning:** Use a pre-trained model (e.g. MobileNet, ResNet) as a backbone for better performance with fewer training images.
- **More classes:** Extend to more waste categories (e.g. organic, hazardous) if data is available.
- **Deployment:** Deploy the Streamlit app or the model (e.g. via REST API) for use in recycling centres or educational kiosks.
- **Mobile app:** Integrate the model into a mobile application for on-the-go waste classification.
