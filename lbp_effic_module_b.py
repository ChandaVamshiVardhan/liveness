import os
import cv2
import numpy as np
import mediapipe as mp
import logging
from skimage.feature import local_binary_pattern

# -------------------------------
# Optional GPU acceleration
# -------------------------------
USE_GPU = False
try:
    import cupy as cp
    USE_GPU = True
    print("[INFO] ? CuPy GPU arrays enabled for processing")
except ImportError:
    import numpy as cp
    USE_GPU = False
    print("[INFO] ? CuPy not available, using CPU numpy arrays")

# -------------------------------
# Setup logging
# -------------------------------
logging.basicConfig(level=logging.INFO)
SKIPPED_DIR = "texture_analysis/skipped"
os.makedirs(SKIPPED_DIR, exist_ok=True)

# Mediapipe models
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

# -------------------------------
# Face Detection and Alignment
# -------------------------------
def detect_face_and_align(image, filename, label, output_dirs, target_size=224):
    bbox_dir, crop_dir, landmark_dir = output_dirs
    os.makedirs(os.path.join(bbox_dir, label), exist_ok=True)
    os.makedirs(os.path.join(crop_dir, label), exist_ok=True)
    os.makedirs(os.path.join(landmark_dir, label), exist_ok=True)

    try:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_detector:
            results = face_detector.process(image_rgb)
            if not results.detections:
                raise ValueError("No face detected")

            detection = results.detections[0]
            bboxC = detection.location_data.relative_bounding_box
            h, w = image.shape[:2]
            x, y, bw, bh = bboxC.xmin, bboxC.ymin, bboxC.width, bboxC.height

            # Expand with margin
            x1 = int((x - 0.3 * bw) * w)
            y1 = int((y - 0.3 * bh) * h)
            x2 = int((x + 1.3 * bw) * w)
            y2 = int((y + 1.3 * bh) * h)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError("Invalid crop size")

            aligned = cv2.resize(crop, (target_size, target_size))

            # Save bbox
            with open(os.path.join(bbox_dir, label, filename.replace(".jpg", ".txt")), "w") as f:
                f.write(f"{x1},{y1},{x2},{y2}")

            # Save crop
            cv2.imwrite(os.path.join(crop_dir, label, filename), aligned)

            # Dummy landmark file
            with open(os.path.join(landmark_dir, label, filename.replace(".jpg", ".txt")), "w") as f:
                f.write("")

            # Auxiliary features
            cx = (x1 + x2) / (2 * w)
            cy = (y1 + y2) / (2 * h)
            aux_features = [cx, cy]

            return aligned, aux_features

    except Exception as e:
        skipped_path = os.path.join(SKIPPED_DIR, f"{label}_{filename}")
        cv2.imwrite(skipped_path, image)
        logging.error(f"[SKIP] {filename}: {str(e)}")
        return None, None

# -------------------------------
# Optimized LBP Feature Extraction
# -------------------------------
def extract_lbp_features(image, radius=3, grid_size=(7, 7)):
    try:
        h, w = image.shape
        cell_h, cell_w = max(1, h // grid_size[0]), max(1, w // grid_size[1])
        features = []

        img_arr = cp.asarray(image) if USE_GPU else image

        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                y0, y1 = i * cell_h, (i + 1) * cell_h
                x0, x1 = j * cell_w, (j + 1) * cell_w
                cell = img_arr[y0:y1, x0:x1]
                cell_np = cp.asnumpy(cell) if USE_GPU else cell
                lbp = local_binary_pattern(cell_np, 8 * radius, radius, method='uniform')
                hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 8 * radius + 3), range=(0, 8 * radius + 2))
                hist = hist.astype('float') / (hist.sum() + 1e-6)
                features.append(hist)

        return np.concatenate(features)
    except Exception as e:
        logging.error(f"extract_lbp_features error: {e}")
        return np.zeros(8 * radius + 2)
