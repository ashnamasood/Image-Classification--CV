# SVM.py
from sklearn.svm import LinearSVC
import numpy as np
import torch
# SVM.py
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier


def svm_classify(train_image_feats, train_labels, test_image_feats, C=0.1):
    categories = np.unique(train_labels)
    models = {}

    # Train one-vs-rest LinearSVC
    for cat in categories:
        clf = LinearSVC(random_state=0, C=C, max_iter=10000)
        
        # FIX: Convert string labels to binary labels properly
        y_bin = np.array([1 if label == cat else -1 for label in train_labels])
        
        clf.fit(train_image_feats, y_bin)

        # Fix: Flatten coef_ and extract scalar intercept
        coef = clf.coef_.flatten()                    # (N,) 
        intercept = clf.intercept_[0]                 # scalar

        models[cat] = {
            'coef': torch.tensor(coef, dtype=torch.float32),
            'intercept': torch.tensor(intercept, dtype=torch.float32)
        }

    # Predict using torch.dot (safe)
    predictions = []
    for feat in test_image_feats:
        scores = {}
        feat_tensor = torch.tensor(feat, dtype=torch.float32)
        for cat, m in models.items():
            score = torch.dot(m['coef'], feat_tensor) + m['intercept']
            scores[cat] = score.item()
        pred = max(scores, key=scores.get)
        predictions.append(pred)

    return predictions, models