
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
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# 
# Argument parser (exactly the command you must use)
# 
parser = argparse.ArgumentParser()
parser.add_argument('--input_folder', type=str, required=True,
                    help='Root folder that contains train/ and test/ sub-folders')
parser.add_argument('--output_folder', type=str, default='results',
                    help='Folder where all images / .pkl files will be saved')
args = parser.parse_args()

DATA_PATH   = args.input_folder
OUT_ROOT    = args.output_folder
os.makedirs(OUT_ROOT, exist_ok=True)


# 0. Categories (fixed order)

CATEGORIES = np.array([
    'Kitchen', 'Store', 'Bedroom', 'LivingRoom', 'Office',
    'Industrial', 'Suburb', 'InsideCity', 'TallBuilding', 'Street',
    'Highway', 'OpenCountry', 'Coast', 'Mountain', 'Forest'
])


# 1. Load dataset (Step 1)

print("\n=== STEP 1 : Loading image paths & labels ===")
train_paths, test_paths, train_labels, test_labels = get_image_paths(DATA_PATH, CATEGORIES)

print(f"Train images : {len(train_paths)}")
print(f"Test  images : {len(test_paths)}")
print("\n--- Sample of the four returned arrays ---")
print("train_image_paths[0] :", train_paths[0])
print("train_labels[0]      :", train_labels[0])
print("test_image_paths[0]  :", test_paths[0])
print("test_labels[0]       :", test_labels[0])

# Convert string labels to integers 
label_to_idx = {label: idx for idx, label in enumerate(CATEGORIES)}
train_labels_int = np.array([label_to_idx[label] for label in train_labels])
test_labels_int = np.array([label_to_idx[label] for label in test_labels])

print(f"Train images : {len(train_paths)}")
print(f"Test  images : {len(test_paths)}")

# Helper: pick one random image per class for visualisation

def sample_per_class(paths, labels, n=1):
    uniq = np.unique(labels)
    samples = {}
    for c in uniq:
        idx = np.where(labels == c)[0]
        chosen = np.random.choice(idx, n, replace=False)
        samples[c] = [paths[i] for i in chosen]
    return samples

train_samples = sample_per_class(train_paths, train_labels, n=1)


# 2. Build vocabularies (Step 2) – 100, 200, 500

print("\n STEP 2 : Building vocabularies (100,200,500) ")
VOCAB_SIZES = [100, 200, 500]

for sz in VOCAB_SIZES:
    pkl_name = join(OUT_ROOT, f'vocab_size_{sz}.pkl')
    if exists(pkl_name):
        print(f"   vocab_size_{sz}.pkl already exists – skipping")
        continue

    print(f"   Building vocab_size={sz} …")
    vocab = build_vocabulary(train_paths, vocab_size=sz)
    with open(pkl_name, 'wb') as f:
        pickle.dump(vocab, f)
    print(f"   Saved {pkl_name}  ({vocab.shape})")


# 3. BoW feature extraction + visualisation 

print("\n=== STEP 3 : Extracting BoW features + visualisations ===")

def plot_histogram(hist, vocab_size, title, save_path):
    plt.figure(figsize=(8, 4))
    plt.bar(np.arange(vocab_size), hist, width=0.8, color='steelblue')
    plt.title(title)
    plt.xlabel('Visual word index')
    plt.ylabel('Normalised count')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def draw_sift_keypoints(img_path, save_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    step = 15
    h, w = gray.shape
    kp = [cv2.KeyPoint(x, y, step) for y in range(0, h, step)
          for x in range(0, w, step)]
    kp, _ = sift.compute(gray, kp)
    out = cv2.drawKeypoints(img, kp, None,
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imwrite(save_path, out)


for sz in VOCAB_SIZES:
    vocab_pkl = join(OUT_ROOT, f'vocab_size_{sz}.pkl')
    with open(vocab_pkl, 'rb') as f:
        vocab = pickle.load(f)                     

    #  TRAIN BoW 
    train_pkl = join(OUT_ROOT, f'train_bow_{sz}.pkl')
    if not exists(train_pkl):
        print(f"   Computing TRAIN BoW (vocab={sz}) …")
        train_feats = get_bags_of_sifts(train_paths, vocab)   
        with open(train_pkl, 'wb') as f:
            pickle.dump(train_feats, f)
    else:
        with open(train_pkl, 'rb') as f:
            train_feats = pickle.load(f)
        print(f"   Loaded TRAIN BoW (vocab={sz})")

    #  TEST BoW 
    test_pkl = join(OUT_ROOT, f'test_bow_{sz}.pkl')
    if not exists(test_pkl):
        print(f"   Computing TEST BoW (vocab={sz}) …")
        test_feats = get_bags_of_sifts(test_paths, vocab)
        with open(test_pkl, 'wb') as f:
            pickle.dump(test_feats, f)
    else:
        with open(test_pkl, 'rb') as f:
            test_feats = pickle.load(f)
        print(f"   Loaded TEST BoW (vocab={sz})")

    #  HISTOGRAM VISUALISATION 
    vis_dir = join(OUT_ROOT, f'histograms_vocab_{sz}')
    os.makedirs(vis_dir, exist_ok=True)

    for cat, paths in train_samples.items():
        img_path = paths[0]
        idx = np.where(train_paths == img_path)[0][0]
        hist = train_feats[idx]

        title = f'{cat} – vocab={sz}'
        save_path = join(vis_dir, f'{cat}_hist.png')
        plot_histogram(hist, sz, title, save_path)      # sz == hist.shape[0]

    # SIFT KEY-POINT IMAGE 
    kp_dir = join(OUT_ROOT, f'keypoints_vocab_{sz}')
    os.makedirs(kp_dir, exist_ok=True)
    for cat, paths in train_samples.items():
        img_path = paths[0]
        save_path = join(kp_dir, f'{cat}_keypoints.jpg')
        draw_sift_keypoints(img_path, save_path)

print("\n=== ALL STEP-1-TO-3 FILES ARE IN", OUT_ROOT, "===")
print("   • vocab_size_*.pkl")
print("   • train_bow_*.pkl  &  test_bow_*.pkl")
print("   • histograms_vocab_*/*.png")
print("   • keypoints_vocab_*/*.jpg")


#STEP 4: CLASSIFICATION (KNN + SVM)

print("\n STEP 4 : Classification (KNN + SVM) ")

K_VALUES = [1, 3, 5, 7]
C_VALUES = [0.1, 1.0, 10.0]
results = []

for sz in VOCAB_SIZES:
    print(f"\n--- VOCAB SIZE = {sz} ---")
    
    # Load BoW
    with open(join(OUT_ROOT, f'train_bow_{sz}.pkl'), 'rb') as f:
        train_feats = pickle.load(f)
    with open(join(OUT_ROOT, f'test_bow_{sz}.pkl'), 'rb') as f:
        test_feats = pickle.load(f)

    #  KNN 
    for k in K_VALUES:
        pred = nearest_neighbor_classify(train_feats, train_labels, test_feats, k=k)
        acc = accuracy_score(test_labels, pred)
        f1 = f1_score(test_labels, pred, average='macro')
        results.append(['KNN', sz, f'k={k}', acc, f1])
        print(f"  KNN k={k} → Acc: {acc:.4f}, F1: {f1:.4f}")

        #  SVM
    for C in C_VALUES:
        pred, models = svm_classify(train_feats, train_labels, test_feats, C=C)
        pred = np.array(pred)  # ← CRITICAL FIX
        acc = accuracy_score(test_labels, pred)
        f1 = f1_score(test_labels, pred, average='macro')
        results.append(['SVM', sz, f'C={C}', acc, f1])
        print(f"  SVM C={C} → Acc: {acc:.4f}, F1: {f1:.4f}")

        # Save confusion matrix + update F1
        cm_path = join(OUT_ROOT, f'confusion_svm_vocab{sz}_C{C}.png')
        f1_from_display = display_results(test_labels, CATEGORIES, pred, save_path=cm_path)
        results[-1][-1] = f1_from_display  # update F1

        # Save model
        model_path = join(OUT_ROOT, f'svm_vocab{sz}_C{C}.pth')
        torch.save(models, model_path)
        print(f"  Model saved: {model_path}")

# SAVE CSV ONCE AT THE END
df_results = pd.DataFrame(results, columns=['Classifier', 'Vocab', 'Param', 'Accuracy', 'F1'])
csv_path = join(OUT_ROOT, 'classification_results.csv')
df_results.to_csv(csv_path, index=False)
print(f"\nALL RESULTS SAVED: {csv_path}")


# STEP 5: Extract Features using ResNet Backbone

print("\n=== STEP 5 : Extract Features using ResNet Backbone ===")

# 1. Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Create datasets & dataloaders
class_to_idx = {label: idx for idx, label in enumerate(CATEGORIES)}
train_dataset = CustomImageDataset(train_paths, train_labels, class_to_idx, transform=transform)
test_dataset = CustomImageDataset(test_paths, test_labels, class_to_idx, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 3. Load ResNet
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
resnet_model = Resnet('resnet18').to(device)
resnet_model.eval()

# 4. Extract features with proper labels
def extract_features_with_labels(model, dataloader, device):
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            feats = model(images)
            features_list.append(feats.cpu().numpy())
            labels_list.append(labels.numpy())
    
    features = np.vstack(features_list)
    labels = np.hstack(labels_list)
    return features, labels

print("Extracting ResNet features for training set...")
train_resnet_feats, train_resnet_labels_int = extract_features_with_labels(resnet_model, train_loader, device)

print("Extracting ResNet features for test set...")
test_resnet_feats, test_resnet_labels_int = extract_features_with_labels(resnet_model, test_loader, device)

print(f"Train ResNet features shape: {train_resnet_feats.shape}")
print(f"Test ResNet features shape: {test_resnet_feats.shape}")

# 5. Convert integer labels back to string labels for KNN/SVM functions
train_resnet_labels_str = [CATEGORIES[idx] for idx in train_resnet_labels_int]
test_resnet_labels_str = [CATEGORIES[idx] for idx in test_resnet_labels_int]

# 6. Save features
with open(join(OUT_ROOT, 'train_resnet_feats.pkl'), 'wb') as f:
    pickle.dump(train_resnet_feats, f)
with open(join(OUT_ROOT, 'test_resnet_feats.pkl'), 'wb') as f:
    pickle.dump(test_resnet_feats, f)
print("ResNet features saved successfully")

# 7. t-SNE Visualization
print("Computing t-SNE...")
plt.figure(figsize=(10, 8))
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_jobs=-1)
features_2d = tsne.fit_transform(train_resnet_feats)
scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=train_resnet_labels_int, cmap='tab10', s=15, alpha=0.7)
plt.legend(*scatter.legend_elements(), title="Classes", loc="upper right", fontsize=8)
plt.title("t-SNE visualization of ResNet features")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.tight_layout()
tsne_path = join(OUT_ROOT, 'resnet_tsne.png')
plt.savefig(tsne_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved t-SNE plot: {tsne_path}")

# 8. Classification with ResNet features (CRITICAL FIX)
results_resnet = []
print("\n--- Classification on ResNet Features ---")

# KNN with ResNet features - Use STRING labels for the function
for k in K_VALUES:
    pred = nearest_neighbor_classify(train_resnet_feats, train_resnet_labels_str, test_resnet_feats, k=k)
    # Convert predictions to integers for accuracy calculation
    pred_int = np.array([label_to_idx[p] for p in pred])
    acc = accuracy_score(test_resnet_labels_int, pred_int)
    f1 = f1_score(test_resnet_labels_int, pred_int, average='macro')
    results_resnet.append(['ResNet-KNN', 'ResNet', f'k={k}', acc, f1])
    print(f"  ResNet+KNN k={k} → Acc: {acc:.4f}, F1: {f1:.4f}")

# SVM with ResNet features - Use STRING labels for the function
for C in C_VALUES:
    pred, models = svm_classify(train_resnet_feats, train_resnet_labels_str, test_resnet_feats, C=C)
    # Convert predictions to integers for accuracy calculation
    pred_int = np.array([label_to_idx[p] for p in pred])
    acc = accuracy_score(test_resnet_labels_int, pred_int)
    f1 = f1_score(test_resnet_labels_int, pred_int, average='macro')
    results_resnet.append(['ResNet-SVM', 'ResNet', f'C={C}', acc, f1])
    print(f"  ResNet+SVM C={C} → Acc: {acc:.4f}, F1: {f1:.4f}")

    # Save confusion matrix - use string labels for display
    cm_path = join(OUT_ROOT, f'confusion_resnet_svm_C{C}.png')
    f1_display = display_results(test_resnet_labels_str, CATEGORIES, pred, save_path=cm_path)
    results_resnet[-1][-1] = f1_display
    
    # Save model
    model_path = join(OUT_ROOT, f'resnet_svm_C{C}.pth')
    torch.save(models, model_path)
    print(f"  Model saved: {model_path}")

# 9. Save results
df_resnet = pd.DataFrame(results_resnet, columns=['Classifier', 'Feature', 'Param', 'Accuracy', 'F1'])
csv_path = join(OUT_ROOT, 'resnet_classification_results.csv')
df_resnet.to_csv(csv_path, index=False)
print(f"\nResNet results saved: {csv_path}")

# STEP 6: t-SNE Plots for BoVW and ResNet

print("\n STEP 6 : t-SNE Plots for BoVW and ResNet ")

#1. Choose ONE BoVW size (e.g., 500)
VOCAB_SIZE_FOR_TSNE = 500

print(f"   Using BoVW vocab size: {VOCAB_SIZE_FOR_TSNE}")

# Load BoVW train features for selected size
bow_pkl = join(OUT_ROOT, f'train_bow_{VOCAB_SIZE_FOR_TSNE}.pkl')
with open(bow_pkl, 'rb') as f:
    bow_feats = pickle.load(f)  # Shape: (1500, 500)

# Use integer labels
bow_labels = train_labels_int  # Shape: (1500,)

# 2. t-SNE for BoVW 
print("   Computing t-SNE for BoVW...")
plt.figure(figsize=(10, 8))

tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_jobs=-1)
features_2d = tsne.fit_transform(bow_feats)

scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=bow_labels, cmap='tab10', s=15, alpha=0.7)
plt.legend(*scatter.legend_elements(), title="Classes", loc="upper right", fontsize=8)
plt.title(f"t-SNE visualization of BoVW features (vocab={VOCAB_SIZE_FOR_TSNE})")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.tight_layout()

bow_tsne_path = join(OUT_ROOT, f'bow_tsne_vocab{VOCAB_SIZE_FOR_TSNE}.png')
plt.savefig(bow_tsne_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved BoVW t-SNE: {bow_tsne_path}")

#3. ResNet t-SNE (already saved in Step 5)
resnet_tsne_path = join(OUT_ROOT, 'resnet_tsne.png')
print(f"   ResNet t-SNE already saved: {resnet_tsne_path}")

print("\nSTEP 6 COMPLETE: Two t-SNE plots generated!")



# STEP 8 : TESTING FUNCTIONS   (fixed version)


# 1. Save train-labels once (run only the first time you train)

if not exists(join(OUT_ROOT, "train_labels.txt")):
    np.savetxt(join(OUT_ROOT, "train_labels.txt"), train_labels, fmt="%s")
    print("Saved train_labels.txt")

# 2. Helper – load train features + labels (BoVW only)

def _load_train_bow(vocab_path):
    """Return (train_feats, train_labels) for the given vocab."""
    vocab_size = os.path.basename(vocab_path).split('_')[-1].split('.')[0]
    train_pkl = join(OUT_ROOT, f"train_bow_{vocab_size}.pkl")
    if not exists(train_pkl):
        raise FileNotFoundError(f"Missing {train_pkl}")
    with open(train_pkl, "rb") as f:
        train_feats = pickle.load(f)

    # labels are saved in Step 1 → always exist after the first run
    labels_path = join(OUT_ROOT, "train_labels.txt")
    if not exists(labels_path):
        raise FileNotFoundError("train_labels.txt not found – run the training steps first")
    train_labels = np.loadtxt(labels_path, dtype=str)

    return train_feats, train_labels


# 3. testing_onOneImage  (BoVW + KNN / SVM)

def testing_onOneImage(path_to_an_image, type, path_to_model=None, path_to_BOW_VOCAB=None):
    """
    Evaluate **one** image with BoVW + KNN or SVM.
    """
    print("\n=== Testing on ONE image ===")
    print(f"Image : {path_to_an_image}")
    print(f"Type  : {type}")

    # ----- 1. sanity-check image path -----
    if not exists(path_to_an_image):
        print("Image file does NOT exist – aborting.")
        return
    img = cv2.imread(path_to_an_image)
    if img is None:
        print("OpenCV could not read the image – aborting.")
        return

    # ----- 2. load vocabulary -----
    if path_to_BOW_VOCAB is None or not exists(path_to_BOW_VOCAB):
        print("Vocab file missing.")
        return
    with open(path_to_BOW_VOCAB, "rb") as f:
        vocab = pickle.load(f)

    # ----- 3. compute BoVW feature for the single image -----
    img_feat = get_bags_of_sifts([path_to_an_image], vocab)   # shape (1, vocab_size)

    # ----- 4. load training data -----
    train_feats, train_labels = _load_train_bow(path_to_BOW_VOCAB)

    # ----- 5. classify -----
    if type.upper() == "KNN":
        pred = nearest_neighbor_classify(train_feats, train_labels, img_feat, k=3)
        pred_label = pred[0]
    elif type.upper() == "SVM":
        if path_to_model is None or not exists(path_to_model):
            print("SVM model file missing.")
            return
        # NOTE: your SVM models are **scikit-learn** objects saved with torch.save
        # → load with pickle (torch.load also works but pickle is safer)
        with open(path_to_model, "rb") as f:
            models = pickle.load(f)
        pred, _ = svm_classify(train_feats, train_labels, img_feat, models=models)
        pred_label = pred[0]
    else:
        print("Invalid classifier – use 'KNN' or 'SVM'.")
        return

    # ----- 6. show result -----
    gt = os.path.basename(os.path.dirname(path_to_an_image))
    print(f"Ground-truth : {gt}")
    print(f"Predicted    : {pred_label}")
    print(f"Correct      : {'YES' if pred_label == gt else 'NO'}")

    # show image with prediction
    cv2.putText(img, f"Pred: {pred_label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Prediction", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("=== Single-image test finished ===\n")
def testing_AllImages(path_to_image_folder, type, path_to_model=None, path_to_BOW_VOCAB=None):
    """
    Evaluate **all test images** in folder using BoVW + KNN or SVM.
    Prints overall accuracy and saves confusion matrix as 'results/confusion_matrix.png'.
    """

    print("\n=== Testing on ALL images ===")
    print(f"Folder : {path_to_image_folder}")
    print(f"Type   : {type}\n")

    # --- 1. Sanity checks ---
    if not os.path.exists(path_to_image_folder):
        print("Test folder does NOT exist – aborting.")
        return
    if path_to_BOW_VOCAB is None or not os.path.exists(path_to_BOW_VOCAB):
        print("Vocab file missing – aborting.")
        return

    # --- 2. Load vocabulary ---
    with open(path_to_BOW_VOCAB, "rb") as f:
        vocab = pickle.load(f)

    # --- 3. Load training features and labels ---
    train_feats, train_labels = _load_train_bow(path_to_BOW_VOCAB)

    # --- 4. Load SVM model if needed ---
    models = None
    if type.upper() == "SVM":
        if path_to_model is None or not os.path.exists(path_to_model):
            print("SVM model file missing – aborting.")
            return
        try:
            import numpy as np
            torch.serialization.add_safe_globals([np._core.multiarray.scalar])
            models = torch.load(path_to_model, weights_only=False)

        except Exception as e:
            print("Error loading SVM model:", e)
            return

    # --- 5. Gather all test image paths and labels ---
    test_image_paths, gt_labels = [], []
    for category in sorted(os.listdir(path_to_image_folder)):
        category_path = os.path.join(path_to_image_folder, category)
        if not os.path.isdir(category_path):
            continue
        imgs = [os.path.join(category_path, f) for f in os.listdir(category_path)
                if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if len(imgs) == 0:
            print(f"[WARN] No images found in {category}")
            continue
        test_image_paths.extend(imgs)
        gt_labels.extend([category] * len(imgs))

    if len(test_image_paths) == 0:
        print("No test images found – aborting.")
        return

    print(f"Total test images found: {len(test_image_paths)}\n")

    # --- 6. Compute BoVW features for all test images ---
    test_feats = get_bags_of_sifts(test_image_paths, vocab)

    # --- 7. Predict using KNN or SVM ---
    print("Classifying test images...")
    if type.upper() == "KNN":
        pred_labels = nearest_neighbor_classify(train_feats, train_labels, test_feats, k=3)
    elif type.upper() == "SVM":
        pred_labels, _ = svm_classify(train_feats, train_labels, test_feats, C=0.1)
    else:
        print("Invalid classifier type – use 'KNN' or 'SVM'.")
        return

    # --- 8. Compute accuracy ---
    correct = sum([1 for gt, pred in zip(gt_labels, pred_labels) if gt == pred])
    acc = correct / len(gt_labels)
    print(f"\nOverall Accuracy : {acc*100:.2f}% ({correct}/{len(gt_labels)})")

    # --- 9. Plot and save confusion matrix ---
    categories = sorted(list(set(gt_labels)))
    cm = confusion_matrix(gt_labels, pred_labels, labels=categories)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=categories)
    disp.plot(cmap='Blues', xticks_rotation=45, colorbar=False)
    plt.title(f"Confusion Matrix ({type}) - Accuracy: {acc*100:.2f}%")

    os.makedirs("results", exist_ok=True)
    plt.savefig("results/confusion_matrix.png", bbox_inches='tight')
    plt.close()

    print("Confusion matrix saved: results/confusion_matrix.png")
    print("=== All-images test finished ===\n")
if __name__ == "__main__":
    
    testing_onOneImage(
        "data/test/Coast/image_0001.jpg",    
        "KNN",                                  # or "SVM"
        None,                                   # model path (None for KNN)
        "results/vocab_size_500.pkl"            
    )

    
    testing_AllImages(
        "data/test",                         # path to test folder
        "SVM",                                  # or "KNN"
        "results/svm_vocab500_C1.0.pth",        # trained SVM model path
        "results/vocab_size_500.pkl"            
    )

