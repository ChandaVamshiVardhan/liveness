import logging
import cv2
import numpy as np
import os
import json
import joblib
from skimage.feature import local_binary_pattern
from skimage.metrics import structural_similarity as ssim
import mediapipe as mp

# Optional GPU acceleration
USE_GPU = False
try:
    import cupy as cp
    USE_GPU = True
    print("[INFO] âœ… CuPy GPU arrays enabled for processing")
except ImportError:
    print("[INFO] âš ï¸ CuPy not available, using CPU numpy arrays")

# Setup logging
logging.basicConfig(
    filename='processing.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
BASE_DIR = "texture_analysis"
BBOX_DIR = os.path.join(BASE_DIR, "bboxes")
CROP_DIR = os.path.join(BASE_DIR, "crops")
LANDMARK_DIR = os.path.join(BASE_DIR, "landmarks")
DIFF_DIR = os.path.join(BASE_DIR, "diffs")
BBOX_MEDIAPIPE_DIR = os.path.join(BASE_DIR, "bboxes_mediapipe")
CROP_MEDIAPIPE_DIR = os.path.join(BASE_DIR, "crops_mediapipe")

mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection

# Ensure directories exist
os.makedirs(BBOX_DIR, exist_ok=True)
os.makedirs(CROP_DIR, exist_ok=True)
os.makedirs(LANDMARK_DIR, exist_ok=True)
os.makedirs(DIFF_DIR, exist_ok=True)
os.makedirs(BBOX_MEDIAPIPE_DIR, exist_ok=True)
os.makedirs(CROP_MEDIAPIPE_DIR, exist_ok=True)


# -------------------------------
# FACE ALIGNMENT
# -------------------------------

def align_face(image, left_eye, right_eye, desired_width=200, desired_height=200, tight_crop=True):
    try:
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        eyes_center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale=1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC)
        eye_dist = np.sqrt((right_eye[0] - left_eye[0])**2 + (right_eye[1] - left_eye[1])**2)
        if tight_crop:
            face_width = int(eye_dist * 2.0)
            face_height = int(face_width * 1.2)
            center_x = eyes_center[0]
            center_y = eyes_center[1]
            offset_y = int(face_height * 0.2)
        else:
            face_width = int(eye_dist * 3.5)
            face_height = int(face_width * 1.4)
            center_x = eyes_center[0]
            center_y = eyes_center[1]
            offset_y = int(face_height * 0.3)
        x1 = max(0, center_x - face_width//2)
        y1 = max(0, center_y - offset_y)
        x2 = min(w, x1 + face_width)
        y2 = min(h, y1 + face_height)
        face_crop = rotated[y1:y2, x1:x2]
        if face_crop.size > 0:
            aligned_face = cv2.resize(face_crop, (desired_width, desired_height))
            return aligned_face
        return None
    except Exception as e:
        logging.error(f"align_face error: {e}")
        return None


def compute_aux_landmark_features(left_eye, right_eye):
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    eye_distance = np.sqrt(dx**2 + dy**2)
    eye_angle = np.degrees(np.arctan2(dy, dx))
    return [eye_distance, eye_angle]


def detect_face_and_align(image, image_name, label, output_dirs):
    try:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        rgb_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        bbox_dir, crop_dir, landmark_dir = output_dirs
        os.makedirs(os.path.join(bbox_dir, label), exist_ok=True)
        os.makedirs(os.path.join(crop_dir, label), exist_ok=True)
        os.makedirs(os.path.join(landmark_dir, label), exist_ok=True)
        with mp_face_detection.FaceDetection(min_detection_confidence=0.5) as detector:
            results = detector.process(rgb_image)
            if results.detections:
                for detection in results.detections:
                    box = detection.location_data.relative_bounding_box
                    h, w = image.shape[:2]
                    x = int(box.xmin * w)
                    y = int(box.ymin * h)
                    bw = int(box.width * w)
                    bh = int(box.height * h)
 #                 # Add 30% margin
#                 # margin_x = int(bw * 0.3)
#                 # margin_y = int(bh * 0.3)
#                 # x = max(0, x - margin_x)
#                 # y = max(0, y - margin_y)
#                 # bw = min(w - x, bw + 2 * margin_x)
#                 # bh = min(h - y, bh + 2 * margin_y)
#                 # Balanced margins: more top space, less bottom

                    margin_x = int(bw * 0.3)
                    margin_top = int(bh * 0.4)
                    margin_bottom = int(bh * 0.2)
                    x = max(0, x - margin_x)
                    y = max(0, y - margin_top)
                    bw = min(w - x, bw + 2 * margin_x)
                    bh = min(h - y, bh + margin_top + margin_bottom)
                    bbox_path = os.path.join(BBOX_MEDIAPIPE_DIR, label, image_name.replace(".jpg", ".json").replace(".png", ".json"))
                    with open(bbox_path, 'w') as f:
                        json.dump({'x': x, 'y': y, 'w': bw, 'h': bh}, f)

                    crop = image[y:y+bh, x:x+bw]
                    if crop.size > 0:
                        aspect = crop.shape[1] / crop.shape[0]
                        target_size = 224
                        if aspect > 1:
                            new_width = target_size
                            new_height = int(target_size / aspect)
                            pad_top = (target_size - new_height) // 2
                            pad_bottom = target_size - new_height - pad_top
                            pad_left = 0
                            pad_right = 0
                        else:
                            new_height = target_size
                            new_width = int(target_size * aspect)
                            pad_left = (target_size - new_width) // 2
                            pad_right = target_size - new_width - pad_left
                            pad_top = 0
                            pad_bottom = 0
                        resized = cv2.resize(crop, (new_width, new_height))
                        resized_crop = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                                          cv2.BORDER_CONSTANT, value=[0, 0, 0] if len(image.shape) == 3 else [0])
                        if len(resized_crop.shape) == 3:
                            resized_crop = cv2.cvtColor(resized_crop, cv2.COLOR_BGR2GRAY)
                        cv2.imwrite(os.path.join(CROP_MEDIAPIPE_DIR, label, image_name), resized_crop)
                    with mp_face_mesh.FaceMesh(static_image_mode=True) as mesh:
                        mesh_result = mesh.process(rgb_image)
                        if mesh_result.multi_face_landmarks:
                            landmarks = [{'x': p.x, 'y': p.y} for p in mesh_result.multi_face_landmarks[0].landmark]
                            left_eye = (int(landmarks[33]['x'] * w), int(landmarks[33]['y'] * h))
                            right_eye = (int(landmarks[263]['x'] * w), int(landmarks[263]['y'] * h))
                            aligned = align_face(gray, left_eye, right_eye, tight_crop=True)
                            if aligned is not None:
                                if len(aligned.shape) == 3:
                                    aligned = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
                                cv2.imwrite(os.path.join(CROP_DIR, label, image_name), aligned)
                                aligned_path = os.path.join(CROP_DIR, label, image_name)
                                cv2.imwrite(aligned_path, aligned)
                                logging.info(f"[SAVED] Aligned face image: {aligned_path}")

                                landmark_path = os.path.join(LANDMARK_DIR, label, image_name.replace(".jpg", ".json").replace(".png", ".json"))
                                with open(landmark_path, 'w') as f:
                                    json.dump(landmarks, f)
                                logging.info(f"[SAVED] Landmark JSON: {landmark_path}")
                                aux_features = compute_aux_landmark_features(left_eye, right_eye)
                                return aligned, aux_features
        return None, [0.0, 0.0]
    except Exception as e:
        logging.error(f"detect_face_and_align error for {image_name}: {e}")
        return None, [0.0, 0.0]
    

def extract_lbp_features(image, radius=3, grid_size=(7, 7)):
    try:
        h, w = image.shape
        cell_h, cell_w = max(1, h // grid_size[0]), max(1, w // grid_size[1])
        features = []

        # GPU-accelerated block
        img_arr = cp.asarray(image) if USE_GPU else image

        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                y0, y1 = i * cell_h, (i + 1) * cell_h
                x0, x1 = j * cell_w, (j + 1) * cell_w
                cell = img_arr[y0:y1, x0:x1]
                if USE_GPU:
                    cell_np = cp.asnumpy(cell)
                else:
                    cell_np = cell
                lbp = local_binary_pattern(cell_np, 8 * radius, radius, method='uniform')
                hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 8 * radius + 3), range=(0, 8 * radius + 2))
                hist = hist.astype('float') / (hist.sum() + 1e-6)
                features.append(hist)
        return np.concatenate(features)
    except Exception as e:
        logging.error(f"extract_lbp_features error: {e}")
        return np.zeros(8 * radius + 2)

def compute_ssim_diff(real_img, fake_img):
    try:
        if real_img is None or fake_img is None:
            raise ValueError("Both real and fake images must be provided")
        if len(real_img.shape) > 2:
            real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)
        if len(fake_img.shape) > 2:
            fake_img = cv2.cvtColor(fake_img, cv2.COLOR_BGR2GRAY)
        real = cv2.resize(real_img, (200, 200))
        fake = cv2.resize(fake_img, (200, 200))
        score, diff = ssim(real, fake, full=True)
        diff = np.nan_to_num(diff, nan=0.0)
        diff = np.abs(diff)
        if diff.max() != diff.min():
            diff = (diff - diff.min()) / (diff.max() - diff.min())
        diff = (diff * 255).astype(np.uint8)
        return diff
    except Exception as e:
        logging.error(f"compute_ssim_diff error: {e}")
        return np.zeros((200, 200), dtype=np.uint8)

# -------------------------------
# MODEL SAVE / LOAD
# -------------------------------
def save_model(model, path):
    joblib.dump(model, path)
    logging.info(f"Model saved: {path}")

def load_model(path):
    model = joblib.load(path)
    logging.info(f"Model loaded: {path}")
    return model
