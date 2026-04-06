[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/JuGqlEvf)
Assignment 3 — Scene Recognition with Bag of Words and ResNet Features

Course: Computer Vision
Instructor: Dr. Mohsen Ali
Student: Your Name / Roll Number
Assignment: 03

Table of contents

Overview

Repository structure (recommended)

Requirements & installation

How to run (main commands + examples)

testing_onOneImage & testing_AllImages — behaviour and examples

Model save / load conventions & troubleshooting (common errors)

What to submit & naming rules (guidelines from instructor)

Report / results instructions

Honor code / collaboration policy

Contact (TA / instructor)

1. Overview

This project implements scene recognition on the 15-scene dataset using:

Bag-of-Visual-Words (BoVW) built from dense SIFT descriptors.

Deep features extracted from a pretrained ResNet backbone.

Two classifiers: K-Nearest Neighbors (KNN) and 1-vs-all Linear SVM.

You will produce feature files, trained models, evaluation results (accuracy, F1, confusion matrices), and visualizations (t-SNE, histograms, keypoint images).

2. Repository structure (recommended)
Assignment_03/
├─ README.md
├─ main.py                       # entry point (takes --input_folder and --output_folder)
├─ utils.py
├─ BOVW.py                       # build_vocabulary, get_bags_of_sifts, plotting
├─ KNN.py                        # nearest_neighbor_classify
├─ SVM.py                        # svm_classify
├─ Resnet_Backbone.py
├─ DataLoader_Resnet.py
├─ results/                      # saved .pkl models / features / plots / confusion matrices
│   ├─ vocab_size_100.pkl
│   ├─ vocab_size_200.pkl
│   ├─ vocab_size_500.pkl
│   ├─ train_bow_500.pkl
│   ├─ test_bow_500.pkl
│   ├─ train_resnet_feats.pkl
│   ├─ test_resnet_feats.pkl
│   └─ confusion_matrix.png
├─ data/
│   ├─ train/
│   └─ test/
└─ report/
    ├─ RollNumber_FirstName_03.pdf
    └─ figures/

3. Requirements & installation

Recommended environment:

Python 3.8 — 3.10

PyTorch (matching your CUDA / CPU configuration)

torchvision

scikit-learn

OpenCV (cv2)

numpy, matplotlib, pandas

Install with pip:

pip install torch torchvision scikit-learn opencv-python numpy matplotlib pandas


(If you use conda, create an env and install accordingly.)

4. How to run (main commands + examples)

Your main.py should accept arguments:

python3 main.py \
  --input_folder "path_to_dataset_root" \
  --output_folder "results"


Typical usage examples included in this repo:

Run full pipeline (build vocab, extract BoVW, train classifiers, extract ResNet features, train SVMs):

python3 main.py --input_folder data --output_folder results


Example—single-image test using your testing function (BoVW + KNN):

# in main.py __main__ or interactive example:
testing_onOneImage(
    "data/test/Coast/image_0001.jpg",   # path_to_an_image
    "KNN",                              # type: "KNN" or "SVM"
    None,                               # path_to_model (None for KNN)
    "results/vocab_size_500.pkl"        # path_to_BOW_VOCAB
)


Example—test all images (BoVW + SVM):

testing_AllImages(
    "data/test",                         # path_to_image_folder
    "SVM",                                # type: "KNN" or "SVM"
    "results/svm_vocab500_C1.0.pth",      # path_to_model
    "results/vocab_size_500.pkl"          # path_to_BOW_VOCAB
)

5. testing_onOneImage & testing_AllImages — expected behaviour

testing_onOneImage(path_to_an_image, type, path_to_model, path_to_BOW_VOCAB)

Loads single image, computes BoVW feature (using path_to_BOW_VOCAB), or uses ResNet extractor if that mode is implemented.

If type == "KNN": uses nearest_neighbor_classify with k=3 (no model file required).

If type == "SVM": loads SVM model from path_to_model and uses svm_classify to predict.

Prints:

Ground-truth label (folder name)

Predicted label

Correct: YES / NO

Saves a visualization image (e.g., results/single_image_prediction.png).

testing_AllImages(path_to_image_folder, type, path_to_model, path_to_BOW_VOCAB)

Iterates over all category subfolders in path_to_image_folder, collects images and ground-truth labels.

Computes BoVW features for all test images (or loads precomputed .pkl features if available).

Predicts labels (KNN or SVM).

Prints overall accuracy and counts.

Saves a confusion matrix image (e.g., results/confusion_matrix.png) and optionally saves CSV of per-class results.