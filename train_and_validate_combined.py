# import os
# import cv2
# import numpy as np
# import pandas as pd
# from sklearn.svm import SVC
# from sklearn.model_selection import StratifiedKFold
# from sklearn.metrics import accuracy_score, classification_report
# from LBP_SSIM_module import detect_face_and_align, extract_lbp_features, compute_ssim_diff, save_model

# DATA_ROOT = "Data/a"
# BBOX_DIR, CROP_DIR, LANDMARK_DIR, DIFF_DIR = "bboxes", "crops", "landmarks", "diffs"
# N_FOLDS = 3
# DIFF_SAVE = True
# FEATURE_SAVE = True
# PREDICTION_SAVE = True
# REPORT_SAVE = True


# def generate_folds():
#     data = []
#     for label in ["real", "fake"]:
#         for fname in os.listdir(os.path.join(DATA_ROOT, label)):
#             if fname.endswith((".jpg", ".png")):
#                 data.append({
#                     "filename": fname,
#                     "label": label,
#                     "full_path": os.path.join(label, fname)
#                 })
#     df = pd.DataFrame(data)
#     df["label_encoded"] = df["label"].map({"real": 1, "fake": 0})
#     skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
#     df["fold"] = -1
#     for fold, (_, val_idx) in enumerate(skf.split(df["filename"], df["label_encoded"])):
#         df.loc[val_idx, "fold"] = fold
#     return df

# def load_data(df, folds, output_dirs, is_val=False, fold_num=None):
#     X, y, features_info = [], [], []
#     real_crop_dir = os.path.join(CROP_DIR, "real")
#     fake_crop_dir = os.path.join(CROP_DIR, "fake")
#     os.makedirs(DIFF_DIR, exist_ok=True)

#     for _, row in df[df["fold"].isin(folds)].iterrows():
#         label = row["label"]
#         path = os.path.join(DATA_ROOT, row["full_path"])
#         image = cv2.imread(path)
#         if image is None:
#             continue

#         aligned, aux_features = detect_face_and_align(image, row["filename"], label, output_dirs)
#         if aligned is None:
#             continue

#         lbp_main = extract_lbp_features(aligned)

#         try:
#             real_crop = cv2.imread(os.path.join(real_crop_dir, row["filename"]), cv2.IMREAD_GRAYSCALE)
#             fake_crop = cv2.imread(os.path.join(fake_crop_dir, row["filename"]), cv2.IMREAD_GRAYSCALE)
#             ssim_img = compute_ssim_diff(real_crop, fake_crop)

#             if DIFF_SAVE and is_val:
#                 # Create a more descriptive filename that includes the label
#                 base_name = os.path.splitext(row['filename'])[0]
#                 diff_name = f"fold{fold_num}_{base_name}_{label}_vs_{'fake' if label == 'real' else 'real'}.jpg"
#                 cv2.imwrite(os.path.join(DIFF_DIR, diff_name), ssim_img)
#                 print(f"[INFO] Saved diff: {diff_name} (comparing {label} with {'fake' if label == 'real' else 'real'})")

#             lbp_ssim = extract_lbp_features(ssim_img)
#         except:
#             lbp_ssim = np.zeros_like(lbp_main)

#         combined = np.concatenate([lbp_main, lbp_ssim, aux_features])
#         X.append(combined)
#         y.append(1 if label == "real" else 0)

#         features_info.append({
#             "filename": row["filename"],
#             "true_label": label,
#             "feature_vector": combined
#         })

#     return X, y, features_info

# def save_predictions(y_true, y_pred, y_prob, filenames, fold):
#     df = pd.DataFrame({
#         "filename": filenames,
#         "true_label": y_true,
#         "predicted_label": y_pred,
#         "probability_real": y_prob
#     })
#     df.to_csv(f"predictions_fold_l{fold}.csv", index=False)
#     print(f"[INFO] Saved predictions_fold_l{fold}.csv")

# def save_report(report_dict, fold):
#     report_path = f"classification_report_fold_l{fold}.txt"
#     with open(report_path, "w") as f:
#         f.write(report_dict)
#     print(f"[INFO] Saved classification_report_fold_l{fold}.txt")

# def save_features(features_info, fold):
#     rows = []
#     for info in features_info:
#         row = {"filename": info["filename"], "true_label": info["true_label"]}
#         row.update({f"f_{i}": v for i, v in enumerate(info["feature_vector"])})
#         rows.append(row)
#     df = pd.DataFrame(rows)
#     df.to_csv(f"features_fold_l{fold}.csv", index=False)
#     print(f"[INFO] Saved features_fold_l{fold}.csv")

# def main():
#     df = generate_folds()
#     output_dirs = (BBOX_DIR, CROP_DIR, LANDMARK_DIR)

#     for fold in range(N_FOLDS):
#         val_folds = [fold]
#         train_folds = [f for f in range(N_FOLDS) if f != fold]

#         print(f"\n[INFO] Fold {fold}: Training on {train_folds}, Validating on {val_folds}")

#         X_train, y_train, _ = load_data(df, train_folds, output_dirs)
#         X_val, y_val, val_features_info = load_data(df, val_folds, output_dirs, is_val=True, fold_num=fold)

#         model = SVC(kernel="linear", probability=True)
#         model.fit(X_train, y_train)
#         preds = model.predict(X_val)
#         probs = model.predict_proba(X_val)[:, 1]
#         acc = accuracy_score(y_val, preds)

#         print(f"[RESULT] Fold {fold} Accuracy: {acc * 100:.2f}%")
#         report = classification_report(y_val, preds, target_names=["fake", "real"])
#         print(report)

#         if REPORT_SAVE:
#             save_report(report, fold)
#         if PREDICTION_SAVE:
#             save_predictions(y_val, preds, probs, [f["filename"] for f in val_features_info], fold)
#         if FEATURE_SAVE:
#             save_features(val_features_info, fold)

#         save_model(model, f"lbp_model_fold_l{fold}.pkl")
#         print(f"[INFO] Saved model to lbp_model_fold_l{fold}.pkl")


# if __name__ == "__main__":
#     main()

import os
import cv2
import numpy as np
import pandas as pd
import logging
import shutil
import csv
import time
from tqdm import tqdm
from datetime import datetime

# Try to use GPU-accelerated SVM
USE_GPU = False
try:
    from numba import cuda
    if cuda.is_available():
        from cuml.svm import SVC  # GPU
        USE_GPU = True
        print("[INFO] ✅ Using GPU-accelerated cuML SVM")
    else:
        from sklearn.svm import SVC
        print("[INFO] ⚠️ CUDA not available, using CPU SVM")
except Exception as e:
    from sklearn.svm import SVC
    print("[INFO] ⚠️ cuML not available, falling back to CPU SVM")

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from lbp_ssim_module_b import (
    detect_face_and_align,
    extract_lbp_features,
    compute_ssim_diff,
    save_model,
)

# ================================
# Setup logging
# ================================
logging.basicConfig(
    filename='processing.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

DATA_ROOT = "All_Data_3"
BBOX_DIR = "texture_analysis/bboxes"
CROP_DIR = "texture_analysis/crops"
LANDMARK_DIR = "texture_analysis/landmarks"
DIFF_DIR = "texture_analysis/diffs"
CROP_MEDIAPIPE_DIR = "texture_analysis/crops_mediapipe"
BBOX_MEDIAPIPE_DIR = "texture_analysis/bboxes_mediapipe"
SKIPPED_DIR = "texture_analysis/skipped_images"
SKIPPED_CSV = "skipped_images.csv"

os.makedirs(SKIPPED_DIR, exist_ok=True)

N_FOLDS = 5
DIFF_SAVE = True
FEATURE_SAVE = True
PREDICTION_SAVE = True
REPORT_SAVE = True

# ================================
# Helper: log skipped images
# ================================
def log_and_skip(image_path, error_message, is_pair=False):
    """
    Log error, append to CSV, and copy image to skipped folder.
    Also handles the corresponding pair image if needed.
    """
    filename = os.path.basename(image_path)
    logging.error(f"Error processing {filename}: {error_message}")
    
    try:
        # Create CSV with headers if it doesn't exist
        if not os.path.exists(SKIPPED_CSV):
            with open(SKIPPED_CSV, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'filename', 'folder', 'error', 'pair_status'])
        
        # Get corresponding pair filename
        if not is_pair:  # Only get pair if this is the original skipped image
            # Determine current and pair folders with robust path handling
            image_path_normalized = image_path.replace("\\", "/")
            current_folder = "real" if "/real/" in image_path_normalized else "fake"
            pair_folder = "fake" if current_folder == "real" else "real"
            
            # Ensure we look in the correct paths
            pair_path = os.path.join(DATA_ROOT, pair_folder, filename)
            if not os.path.exists(pair_path):
                # Try alternate path construction
                base_name = os.path.splitext(filename)[0]
                possible_pair_names = [
                    f"{base_name}.jpg",
                    f"{base_name}.png",
                    filename
                ]
                for pair_name in possible_pair_names:
                    test_path = os.path.join(DATA_ROOT, pair_folder, pair_name)
                    if os.path.exists(test_path):
                        pair_path = test_path
                        filename = pair_name  # Update filename to match the found pair
                        break
            
            # Create unique filenames for skipped folder
            original_save_name = f"{current_folder}_{filename}"
            pair_save_name = f"{pair_folder}_{filename}"
            
            # Copy both images to skipped folder first (to avoid file not found errors)
            os.makedirs(SKIPPED_DIR, exist_ok=True)
            shutil.copy2(image_path, os.path.join(SKIPPED_DIR, original_save_name))
            
            # Handle pair image
            if os.path.exists(pair_path):
                shutil.copy2(pair_path, os.path.join(SKIPPED_DIR, pair_save_name))
                # Log both images
                with open(SKIPPED_CSV, 'a', newline='') as f:
                    writer = csv.writer(f)
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    writer.writerow([timestamp, filename, current_folder, error_message, 'pair_exists'])
                    writer.writerow([timestamp, filename, pair_folder, 'Paired skip', 'pair_exists'])
                
                # Remove both images from original locations
                os.remove(image_path)
                os.remove(pair_path)
                
                # Verify both images were properly moved to skipped folder
                skipped_original = os.path.join(SKIPPED_DIR, original_save_name)
                skipped_pair = os.path.join(SKIPPED_DIR, pair_save_name)
                
                if not os.path.exists(skipped_original) or not os.path.exists(skipped_pair):
                    logging.error(f"Failed to verify skipped images for {filename}")
                    # If verification fails, try to restore any images that were moved
                    if os.path.exists(skipped_original):
                        shutil.move(skipped_original, image_path)
                    if os.path.exists(skipped_pair):
                        shutil.move(skipped_pair, pair_path)
                    return None
                
                logging.info(f"Successfully skipped pair: {filename} from both {current_folder} and {pair_folder} folders")
                return filename
            else:
                # Log single image skip
                with open(SKIPPED_CSV, 'a', newline='') as f:
                    writer = csv.writer(f)
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    writer.writerow([timestamp, filename, current_folder, error_message, 'no_pair'])
                
                # Remove only the problematic image
                os.remove(image_path)
                logging.warning(f"Skipped single image {filename} from {current_folder} - no pair found")
                return None
    except Exception as e:
        logging.error(f"Error in log_and_skip for {filename}: {str(e)}")
        return None

# ================================
# Generate folds
# ================================
def generate_folds():
    data = []
    for label in ["real", "fake"]:
        folder = os.path.join(DATA_ROOT, label)
        for fname in os.listdir(folder):
            if fname.lower().endswith((".jpg", ".png")):
                data.append({
                    "filename": fname,
                    "label": label,
                    "full_path": os.path.join(label, fname)
                })
    df = pd.DataFrame(data)
    df["label_encoded"] = df["label"].map({"real": 1, "fake": 0})
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df["filename"], df["label_encoded"])):
        df.loc[val_idx, "fold"] = fold
    return df

# ================================
# Load data with crash handling
# ================================
def load_data(df, folds, output_dirs, is_val=False, fold_num=None):
    X, y, features_info = [], [], []
    real_crop_dir = os.path.join(CROP_MEDIAPIPE_DIR, "real")
    fake_crop_dir = os.path.join(CROP_MEDIAPIPE_DIR, "fake")
    os.makedirs(DIFF_DIR, exist_ok=True)

    # Keep track of skipped images
    skipped_pairs = set()

    fold_data = df[df["fold"].isin(folds)]
    for _, row in tqdm(fold_data.iterrows(), total=len(fold_data), desc=f"Loading fold {folds}"):
        label = row["label"]
        filename = row["filename"]
        
        # Skip if this image is part of a previously skipped pair
        if filename in skipped_pairs:
            logging.info(f"Skipping {filename} as its pair was previously skipped")
            continue
            
        path = os.path.join(DATA_ROOT, row["full_path"])
        try:
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                # Log the skip and get the pair filename
                pair_filename = log_and_skip(path, "Image could not be read or is None.")
                if pair_filename:
                    skipped_pairs.add(pair_filename)
                continue

            aligned, aux_features = detect_face_and_align(image, filename, label, output_dirs)
            if aligned is None:
                # Log the skip and get the pair filename
                pair_filename = log_and_skip(path, "Face detection/alignment failed.")
                if pair_filename:
                    skipped_pairs.add(pair_filename)
                continue

            # Ensure grayscale
            if len(aligned.shape) == 3:
                aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            else:
                aligned_gray = aligned

            lbp_main = extract_lbp_features(aligned_gray)

            # SSIM difference computation
            try:
                real_crop = cv2.imread(os.path.join(real_crop_dir, row["filename"]), cv2.IMREAD_GRAYSCALE)
                fake_crop = cv2.imread(os.path.join(fake_crop_dir, row["filename"]), cv2.IMREAD_GRAYSCALE)
                ssim_img = compute_ssim_diff(real_crop, fake_crop)
                if DIFF_SAVE and is_val:
                    cv2.imwrite(os.path.join(DIFF_DIR, f"fold{fold_num}_{row['filename']}"), ssim_img)
                lbp_ssim = extract_lbp_features(ssim_img)
            except Exception as e:
                logging.warning(f"SSIM diff failed for {row['filename']}: {e}")
                lbp_ssim = np.zeros_like(lbp_main)

            combined = np.concatenate([lbp_main, lbp_ssim, aux_features])
            X.append(combined)
            y.append(1 if label == "real" else 0)
            features_info.append({
                "filename": row["filename"],
                "true_label": label,
                "feature_vector": combined
            })

        except Exception as e:
            log_and_skip(path, str(e))
            continue

    return X, y, features_info

# ================================
# Save predictions
# ================================
def save_predictions(y_true, y_pred, y_prob, filenames, fold):
    df = pd.DataFrame({
        "filename": filenames,
        "true_label": y_true,
        "predicted_label": y_pred,
        "probability_real": y_prob
    })
    df.to_csv(f"predictions_fold_{fold}.csv", index=False)
    print(f"[INFO] Saved predictions_fold_{fold}.csv")

# ================================
# Save classification report
# ================================
def save_report(report_dict, fold):
    report_path = f"classification_report_fold_{fold}.txt"
    with open(report_path, "w") as f:
        f.write(report_dict)
    print(f"[INFO] Saved classification_report_fold_{fold}.txt")

# ================================
# Save extracted features
# ================================
def save_features(features_info, fold):
    rows = []
    for info in features_info:
        row = {"filename": info["filename"], "true_label": info["true_label"]}
        row.update({f"f_{i}": v for i, v in enumerate(info["feature_vector"])})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"features_fold_{fold}.csv", index=False)
    print(f"[INFO] Saved features_fold_{fold}.csv")

# ================================
# Main pipeline
# ================================
def main():
    df = generate_folds()
    output_dirs = (BBOX_MEDIAPIPE_DIR, CROP_MEDIAPIPE_DIR, LANDMARK_DIR)

    for fold in range(N_FOLDS):
        val_folds = [fold]
        train_folds = [f for f in range(N_FOLDS) if f != fold]

        print(f"\n[INFO] Fold {fold}: Training on {train_folds}, Validating on {val_folds}")
        logging.info(f"Starting fold {fold}")

        X_train, y_train, _ = load_data(df, train_folds, output_dirs)
        X_val, y_val, val_features_info = load_data(df, val_folds, output_dirs, is_val=True, fold_num=fold)

        model = SVC(kernel="linear", probability=True)
        start_time = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start_time
        print(f"[INFO] Fold {fold}: Training completed in {elapsed:.2f} seconds")
        logging.info(f"Fold {fold}: Training completed in {elapsed:.2f} seconds")
        preds = model.predict(X_val)
        probs = model.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, preds)

        print(f"[RESULT] Fold {fold} Accuracy: {acc * 100:.2f}%")
        report = classification_report(y_val, preds, target_names=["fake", "real"])
        print(report)

        if REPORT_SAVE:
            save_report(report, fold)
        if PREDICTION_SAVE:
            save_predictions(y_val, preds, probs, [f["filename"] for f in val_features_info], fold)
        if FEATURE_SAVE:
            save_features(val_features_info, fold)

        save_model(model, f"lbp_gpu_model_fold_{fold}.pkl")
        print(f"[INFO] Saved model to lbp_gpu_model_fold_{fold}.pkl")
        logging.info(f"Completed fold {fold}")

if __name__ == "__main__":
    main()
