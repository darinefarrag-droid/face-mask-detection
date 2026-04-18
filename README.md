# Face Mask Detection System

##  Overview

This project is a computer vision application that detects whether a person is wearing a face mask or not. It combines object detection and deep learning classification to analyze images and display results with bounding boxes and labels.


##  Features

* Detects people in images using YOLOv8
* Classifies mask vs no mask using a trained CNN model
* Displays results with bounding boxes and clear labels
* Simple and easy-to-run interface (image upload)


##  How It Works

1. The system takes an input image selected by the user.
2. A YOLOv8 model is used to detect people in the image.
3. The detected region (bounding box) of the person is extracted.
4. The extracted image is preprocessed (resized, normalized, and converted to RGB).
5. The processed image is passed to a trained CNN model.
6. The model predicts one of the following:
   * **MASK**
   * **NO MASK**
7. The final result is displayed on the image with a bounding box and label.


##  Technologies Used

* Python
* OpenCV
* TensorFlow / Keras
* YOLOv8 (Ultralytics)
* NumPy


##  Project Structure

face-mask-detection/
│
├── model/
│   └── mask_model.h5
│
├── images/
│   └── test images
│
├── main.py
├── README.md
└── .gitignore
