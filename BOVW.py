
# BOVW.py   

import cv2
import numpy as np
from sklearn.cluster import KMeans
import pickle
from os.path import exists

# Global variable – will be set by main.py for every vocab size
_CURRENT_VOCAB = None

def build_vocabulary(image_paths, vocab_size):
    """Build vocabulary and save it as vocab_size_X.pkl (called from main.py)"""
    descriptors = []
    sift = cv2.SIFT_create()
    step = 12                                 # ~400-500 descriptors per image
    for path in image_paths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:  continue
        h, w = img.shape
        kp = [cv2.KeyPoint(x, y, step) for y in range(0, h, step)
                                      for x in range(0, w, step)]
        _, des = sift.compute(img, kp)
        if des is not None:
            descriptors.append(des)
    if not descriptors:
        raise ValueError("No descriptors found")

    all_des = np.vstack(descriptors)
    if all_des.shape[0] > 120000:               # safety sub-sample
        idx = np.random.choice(all_des.shape[0], 120000, replace=False)
        all_des = all_des[idx]

    kmeans = KMeans(n_clusters=vocab_size, random_state=0, n_init=10)
    kmeans.fit(all_des)
    vocab = kmeans.cluster_centers_
    return vocab                               # caller saves it


def get_bags_of_sifts(image_paths, vocab):
    """
    Build BoW histograms **using the supplied vocab** (no global file).
    Randomly keeps ~400-500 descriptors per image.
    """
    global _CURRENT_VOCAB
    _CURRENT_VOCAB = vocab
    vocab_size = vocab.shape[0]

    image_feats = np.zeros((len(image_paths), vocab_size), dtype=np.float32)
    sift = cv2.SIFT_create()
    step = 12

    for i, path in enumerate(image_paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:  continue
        h, w = img.shape
        kp = [cv2.KeyPoint(x, y, step) for y in range(0, h, step)
                                      for x in range(0, w, step)]
        _, des = sift.compute(img, kp)
        if des is None or des.shape[0] == 0:
            continue

        # ---- keep 400-500 random descriptors ----
        if des.shape[0] > 500:
            idx = np.random.choice(des.shape[0], 500, replace=False)
            des = des[idx]

        # L2 distance to every visual word
        dist = np.sum((des[:, None, :] - vocab[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dist, axis=1)

        hist = np.bincount(assign, minlength=vocab_size).astype(np.float32)
        hist /= hist.sum()                     # L1 normalisation
        image_feats[i] = hist

    return image_feats