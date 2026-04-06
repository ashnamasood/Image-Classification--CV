
# BSCS23058
# Ashna Masood
# ASM 3

import argparse
import os
import pickle
import numpy as np
import cv2
import matplotlib.pyplot as plt
from os.path import exists, join
from utils import get_image_paths, display_results
from BOVW import build_vocabulary, get_bags_of_sifts
from KNN import nearest_neighbor_classify
from SVM import svm_classify
from sklearn.metrics import accuracy_score, f1_score
import torch  
from sklearn.manifold import TSNE
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from DataLoader_Resnet import CustomImageDataset
from Resnet_Backbone import Resnet
from main import testing_onOneImage, testing_AllImages
if __name__ == "__main__":
    # Example: single image test (BoVW + KNN)
    testing_onOneImage(
        "dataset/test/Coast/image_0001.jpg",    # path to one test image
        "KNN",                                  # or "SVM"
        None,                                   # model path (None for KNN)
        "results/vocab_size_500.pkl"            # path to your saved vocab
    )

    # Example: test all images in test folder (BoVW + SVM)
    testing_AllImages(
        "dataset/test",                         # path to test folder
        "SVM",                                  # or "KNN"
        "results/svm_vocab500_C1.0.pth",        # trained SVM model path
        "results/vocab_size_500.pkl"            # vocab file path
    )
