import os
import cv2
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from lbp_effic_module_b import detect_face_and_align, extract_lbp_features

# Paths and configuration
REAL_DIR = "/root/liveness/All_Data/real"
FAKE_DIR = "/root/liveness/fake_cropped_3"
OUTPUT_DIR = "lbp_svm_models_combined_5"
BBOX_DIR = "texture_analysis_combined_5/bboxes"
CROP_DIR = "texture_analysis_combined_5/crops"
LANDMARK_DIR = "texture_analysis_combined_5/landmarks"
SKIPPED_CSV = "skipped_images_lbp_combined_5.csv"
TARGET_SIZE = 224
N_FOLDS = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Try to use GPU SVM
USE_GPU = False
try:
    from cuml.svm import LinearSVC as cuLinearSVC
    import cudf
    USE_GPU = True
    print("[INFO] ? cuML GPU SVM is available.")
except ImportError:
    print("[WARNING] ? cuML not found, using CPU LinearSVC.")

# Gather dataset
image_list = []
for label_dir, label_value in [(REAL_DIR, 1), (FAKE_DIR, 0)]:
    for fname in os.listdir(label_dir):
        path = os.path.join(label_dir, fname)
        if fname.lower().endswith((".jpg", ".png")):
            image_list.append((path, fname, label_value))

# Parallel preprocessing function
def preprocess_image(path, fname, label):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, (path, "Image read failed")
    aligned, aux_features = detect_face_and_align(image, fname, "real" if label == 1 else "fake",
                                                  (BBOX_DIR, CROP_DIR, LANDMARK_DIR),
                                                  target_size=TARGET_SIZE)
    if aligned is None:
        return None, (path, "Face align failed")
    lbp = extract_lbp_features(aligned)
    combined = np.concatenate([lbp, aux_features])
    return (combined, label, fname), None

# Run in parallel
results = Parallel(n_jobs=-1)(delayed(preprocess_image)(path, fname, label) for path, fname, label in tqdm(image_list))

# Initialize result containers
features = []
final_labels = []
filenames = []
skipped = []

# Unpack results
for res, error in results:
    if error:
        skipped.append(error)
    else:
        combined, label, fname = res
        features.append(combined)
        final_labels.append(label)
        filenames.append(fname)

# Save skipped
pd.DataFrame(skipped, columns=["image_path", "reason"]).to_csv(SKIPPED_CSV, index=False)

# Prepare arrays
features = np.array(features)
labels = np.array(final_labels)

# K-Fold training
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(skf.split(features, labels)):
    fname_suffix = f"fold_{fold}"
    model_path = os.path.join(OUTPUT_DIR, f"lbp_model_{fname_suffix}.pkl")

    if os.path.exists(model_path):
        print(f"[INFO] Fold {fold} already done. Skipping.")
        continue

    print(f"\n[INFO] Fold {fold}")
    X_train, y_train = features[train_idx], labels[train_idx]
    X_val, y_val = features[val_idx], labels[val_idx]

    # GPU or CPU model
    if USE_GPU:
        X_train_gpu = cudf.DataFrame(X_train.astype(np.float32))
        y_train_gpu = cudf.Series(y_train)
        model = cuLinearSVC(max_iter=1000, C=1.0)
        model.fit(X_train_gpu, y_train_gpu)
        X_val_gpu = cudf.DataFrame(X_val.astype(np.float32))
        preds = model.predict(X_val_gpu).to_numpy()
        scores = model.decision_function(X_val_gpu).to_numpy()
    else:
        model = LinearSVC(max_iter=1000, C=1.0)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        scores = model.decision_function(X_val)

    # Save model
    joblib.dump(model, model_path)

    # Save predictions
    pred_labels = ["REAL" if p == 1 else "FAKE" for p in preds]
    true_labels = ["REAL" if y == 1 else "FAKE" for y in y_val]
    df = pd.DataFrame({
        "image_name": [filenames[i] for i in val_idx],
        "actual_label": true_labels,
        "predicted_label": pred_labels,
        "decision_score": scores
    })
    df.to_csv(f"predictions_{fname_suffix}_combined_5.csv", index=False)

    # Save features
    pd.DataFrame(X_val).to_csv(f"features_{fname_suffix}_combined_5.csv", index=False)

    # Classification report
    report = classification_report(y_val, preds, target_names=["FAKE", "REAL"])
    with open(f"classification_report_{fname_suffix}_combined_5.txt", "w") as f:
        f.write(report)
