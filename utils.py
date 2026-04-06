# utils.py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import seaborn as sns
import os
import glob

def perf_measure(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return [TP, FP, TN, FN]

def display_results(test_labels, categories, predicted_categories, save_path=None):
    df = pd.DataFrame(columns=['Category', 'TP', 'FP', 'TN', 'FN'])
    for cat in categories:
        y_true_bin = (np.array(test_labels) == cat).astype(int)
        y_pred_bin = (np.array(predicted_categories) == cat).astype(int)

        row = [cat] + perf_measure(y_true_bin, y_pred_bin)
        df = pd.concat([df, pd.DataFrame([row], columns=df.columns)], ignore_index=True)
    print("\nPer-Class Performance:")
    print(df.to_string(index=False))

    label_to_id = {label: i for i, label in enumerate(categories)}
    y_true = np.array([label_to_id[l] for l in test_labels])
    y_pred = np.array([label_to_id[l] for l in predicted_categories])

    cm = confusion_matrix(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')

    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=categories, yticklabels=categories,
                cbar=True, linewidths=0.5)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   Saved: {save_path}")
    plt.close()

    print(f"   Macro F1: {f1:.4f}\n")
    return f1

def get_image_paths(data_path, categories):
    train_paths, train_labels = [], []
    for cat in categories:
        imgs = glob.glob(os.path.join(data_path, 'train', cat, '*.*'))
        train_paths.extend(imgs)
        train_labels.extend([cat] * len(imgs))

    test_paths, test_labels = [], []
    for cat in os.listdir(os.path.join(data_path, 'test')):
        imgs = glob.glob(os.path.join(data_path, 'test', cat, '*.*'))
        test_paths.extend(imgs)
        test_labels.extend([cat] * len(imgs))

    return (np.array(train_paths), np.array(test_paths),
            np.array(train_labels), np.array(test_labels))