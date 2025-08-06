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
import gc
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

# ================================
# Try to use GPU-accelerated SVM
# ================================
USE_GPU = False
try:
    from numba import cuda
    if cuda.is_available():
        from cuml.svm import LinearSVC, SVC
        import cudf
        USE_GPU = True
        print("[INFO] ? CUDA GPU detected, cuML SVM available")
    else:
        from sklearn.svm import SVC
        print("[INFO] ?? CUDA not available, using CPU SVM")
except Exception:
    from sklearn.svm import SVC
    print("[INFO] ?? cuML not available, falling back to CPU SVM")

try:
    import cudf
except ImportError:
    cudf = None

from lbp_ssim_module_b import (
    detect_face_and_align,
    extract_lbp_features,
    compute_ssim_diff,
    save_model,
)

# ================================
# Setup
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

N_FOLDS = 25
N_JOBS = max(1, os.cpu_count() - 1)  # Use all CPU cores minus 1
DIFF_SAVE = True
FEATURE_SAVE = True
PREDICTION_SAVE = True
REPORT_SAVE = True

# ================================
# Helper: log skipped images
# ================================
def log_and_skip(image_path, error_message, is_pair=False):
    filename = os.path.basename(image_path)
    logging.error(f"Error processing {filename}: {error_message}")
    try:
        if not os.path.exists(SKIPPED_CSV):
            with open(SKIPPED_CSV, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'filename', 'folder', 'error', 'pair_status'])

        if not is_pair:
            image_path_normalized = image_path.replace("\\", "/")
            current_folder = "real" if "/real/" in image_path_normalized else "fake"
            pair_folder = "fake" if current_folder == "real" else "real"
            pair_path = os.path.join(DATA_ROOT, pair_folder, filename)
            if not os.path.exists(pair_path):
                base_name = os.path.splitext(filename)[0]
                for ext in [".jpg", ".png"]:
                    test_path = os.path.join(DATA_ROOT, pair_folder, base_name+ext)
                    if os.path.exists(test_path):
                        pair_path = test_path
                        filename = base_name+ext
                        break
            original_save_name = f"{current_folder}_{filename}"
            pair_save_name = f"{pair_folder}_{filename}"
            shutil.copy2(image_path, os.path.join(SKIPPED_DIR, original_save_name))
            if os.path.exists(pair_path):
                shutil.copy2(pair_path, os.path.join(SKIPPED_DIR, pair_save_name))
                with open(SKIPPED_CSV, 'a', newline='') as f:
                    writer = csv.writer(f)
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    writer.writerow([timestamp, filename, current_folder, error_message, 'pair_exists'])
                    writer.writerow([timestamp, filename, pair_folder, 'Paired skip', 'pair_exists'])
                os.remove(image_path)
                os.remove(pair_path)
                return filename
            else:
                with open(SKIPPED_CSV, 'a', newline='') as f:
                    writer = csv.writer(f)
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    writer.writerow([timestamp, filename, current_folder, error_message, 'no_pair'])
                os.remove(image_path)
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
                data.append({"filename": fname, "label": label, "full_path": os.path.join(label, fname)})
    df = pd.DataFrame(data)
    df["label_encoded"] = df["label"].map({"real": 1, "fake": 0})
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df["filename"], df["label_encoded"])):
        df.loc[val_idx, "fold"] = fold
    return df

# ================================
# Process single image
# ================================
def process_image(row, output_dirs, is_val=False, fold_num=None):
    try:
        label = row["label"]
        filename = row["filename"]
        path = os.path.join(DATA_ROOT, row["full_path"])
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            log_and_skip(path, "Image could not be read or is None.")
            return None

        aligned, aux_features = detect_face_and_align(image, filename, label, output_dirs)
        if aligned is None:
            log_and_skip(path, "Face detection/alignment failed.")
            return None

        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY) if len(aligned.shape) == 3 else aligned
        lbp_main = extract_lbp_features(aligned_gray)

        real_crop_dir = os.path.join(CROP_MEDIAPIPE_DIR, "real")
        fake_crop_dir = os.path.join(CROP_MEDIAPIPE_DIR, "fake")
        try:
            real_crop = cv2.imread(os.path.join(real_crop_dir, filename), cv2.IMREAD_GRAYSCALE)
            fake_crop = cv2.imread(os.path.join(fake_crop_dir, filename), cv2.IMREAD_GRAYSCALE)
            ssim_img = compute_ssim_diff(real_crop, fake_crop)
            if DIFF_SAVE and is_val:
                cv2.imwrite(os.path.join(DIFF_DIR, f"fold{fold_num}_{filename}"), ssim_img)
            lbp_ssim = extract_lbp_features(ssim_img)
        except Exception:
            lbp_ssim = np.zeros_like(lbp_main)

        combined = np.concatenate([lbp_main, lbp_ssim, aux_features])
        return combined, 1 if label == "real" else 0, {"filename": filename, "true_label": label, "feature_vector": combined}
    except Exception as e:
        log_and_skip(row["full_path"], str(e))
        return None

# ================================
# Load data with parallelization
# ================================
def load_data(df, folds, output_dirs, is_val=False, fold_num=None):
    results = Parallel(n_jobs=N_JOBS)(
        delayed(process_image)(row, output_dirs, is_val, fold_num)
        for _, row in df[df["fold"].isin(folds)].iterrows()
    )
    X, y, features_info = [], [], []
    for res in results:
        if res:
            X.append(res[0])
            y.append(res[1])
            features_info.append(res[2])
    return X, y, features_info

# ================================
# Save helpers
# ================================
def save_predictions(y_true, y_pred, y_score, filenames, fold):
    real_image_paths = []
    fake_image_paths = []

    for fname in filenames:
        # Construct paths
        real_path = os.path.abspath(os.path.join(DATA_ROOT, "real", fname))
        fake_path = os.path.abspath(os.path.join(DATA_ROOT, "fake", fname))

        # Fallback if file extension differs
        if not os.path.exists(real_path):
            base = os.path.splitext(fname)[0]
            for ext in [".jpg", ".png", ".jpeg"]:
                test_path = os.path.abspath(os.path.join(DATA_ROOT, "real", base+ext))
                if os.path.exists(test_path):
                    real_path = test_path
                    break

        if not os.path.exists(fake_path):
            base = os.path.splitext(fname)[0]
            for ext in [".jpg", ".png", ".jpeg"]:
                test_path = os.path.abspath(os.path.join(DATA_ROOT, "fake", base+ext))
                if os.path.exists(test_path):
                    fake_path = test_path
                    break

        # Convert to clickable file URI if exists, else keep NA
        real_image_paths.append(f'=HYPERLINK("file:///{real_path}")' if os.path.exists(real_path) else "NA")

        fake_image_paths.append(f'=HYPERLINK("file:///{fake_path}")' if os.path.exists(fake_path) else "NA")

    # Save CSV
    pd.DataFrame({
        "filename": filenames,
        "true_label": y_true,
        "predicted_label": y_pred,
        "decision_score": y_score,
        "real_image": real_image_paths,
        "fake_image": fake_image_paths
    }).to_csv(f"predictions_new_fold_{fold}.csv", index=False)
def save_features(features_info, fold):
    rows = []
    for info in features_info:
        row = {"filename": info["filename"], "true_label": info["true_label"]}
        row.update({f"f_{i}": v for i, v in enumerate(info["feature_vector"])})
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"features_fold_new_{fold}.csv", index=False)

def get_scores(model, X):
    """
    Returns decision scores if available,
    otherwise uses probabilities or predictions.
    Works for both CPU and GPU models.
    """
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    elif hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    else:
        return model.predict(X)


# ================================
# Main pipeline
# ================================
def main():
    df = generate_folds()
    output_dirs = (BBOX_MEDIAPIPE_DIR, CROP_MEDIAPIPE_DIR, LANDMARK_DIR)

    for fold in range(N_FOLDS):
        # Resume: skip already processed folds
        if os.path.exists(f"lbp_gpu_model_new_fold_{fold}.pkl"):
            print(f"[INFO] Fold {fold} already processed. Skipping.")
            continue

        print(f"\n[INFO] Fold {fold}: Training on all but fold {fold}, validating on fold {fold}")
        logging.info(f"Starting fold {fold}")
        X_train, y_train, _ = load_data(df, [f for f in range(N_FOLDS) if f != fold], output_dirs)
        X_val, y_val, val_features_info = load_data(df, [fold], output_dirs, is_val=True, fold_num=fold)

        # Choose model
        if USE_GPU:
            try:
                model = LinearSVC()
                print("[INFO] Using cuML LinearSVC (GPU)")
            except Exception:
                model = SVC(kernel="linear")
                print("[INFO] Using cuML SVC (GPU fallback)")
        else:
            model = SVC(kernel="linear")
            print("[INFO] Using sklearn SVC (CPU)")

        print(f"[DEBUG] Model class: {type(model)}")
        start_time = time.time()

        if USE_GPU and cudf is not None:
            X_train_gpu = cudf.DataFrame(np.array(X_train, dtype=np.float32))
            y_train_gpu = cudf.Series(np.array(y_train, dtype=np.int32))
            X_val_gpu = cudf.DataFrame(np.array(X_val, dtype=np.float32))
            model.fit(X_train_gpu, y_train_gpu)
            preds = model.predict(X_val_gpu).to_numpy()
            # ? Use decision scores instead of hard 0/1 probabilities
            scores = model.decision_function(X_val_gpu).to_numpy()
            #scores = get_scores(model, X_val_gpu)
            #scores = scores.to_numpy() if hasattr(scores, "to_numpy") else scores
        else:
            X_train, y_train = np.array(X_train), np.array(y_train)
            X_val, y_val = np.array(X_val), np.array(y_val)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            # ? Use decision scores on CPU too
            scores = model.decision_function(X_val)
            #scores = get_scores(model, X_val)

        # (Your entire code as above until the end of the loop)

        elapsed = time.time() - start_time
        print(f"[INFO] Fold {fold}: Training completed in {elapsed:.2f} seconds")

        acc = accuracy_score(y_val, preds)
        print(f"[RESULT] Fold {fold} Accuracy: {acc * 100:.2f}%")
        acc = accuracy_score(y_val, preds)
        print(f"Accuracy: {acc * 100:.2f}%")

        # Combine accuracy + classification report
        report = classification_report(y_val, preds, target_names=["fake", "real"])  
        full_report = f"Accuracy: {acc * 100:.2f}%\n\n{report}"

        if REPORT_SAVE:
            with open(f"classification_report_new_fold_{fold}.txt", "w") as f:
               f.write(full_report)
        if PREDICTION_SAVE:
            save_predictions(y_val, preds, scores, [f["filename"] for f in val_features_info], fold)
        if FEATURE_SAVE:
            save_features(val_features_info, fold)
        save_model(model, f"lbp_gpu_model_new_fold_{fold}.pkl")
        print(f"[INFO] Saved model to lbp_gpu_model_new_fold_{fold}.pkl")
        logging.info(f"Completed fold {fold}")

        # ? Fixed: Remove `probs`, replaced with `scores`
        del X_train, y_train, X_val, y_val, preds, scores
        gc.collect()

    # ? Post-run folder check
    print("\n[INFO] ======= Folder Content Check =======")
    output_folders = [DIFF_DIR, CROP_MEDIAPIPE_DIR, BBOX_MEDIAPIPE_DIR, SKIPPED_DIR]
    for folder in output_folders:
        file_count = sum(len(files) for _, _, files in os.walk(folder)) if os.path.exists(folder) else 0
        if file_count == 0:
            print(f"[WARNING] ?? Folder '{folder}' is empty!")
        else:
            print(f"[INFO] ? Folder '{folder}' contains {file_count} files.")


if __name__ == "__main__":
    main()

