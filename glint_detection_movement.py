import cv2
import numpy as np
import mediapipe as mp

# Initialize Mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

# Optical Flow parameters (Lucas-Kanade)
lk_params = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))                                                                                                         

# Previous frame & glints for tracking

prev_gray = None  
prev_glints = None  


# Liveness scoring weights (Tweak based on experiments)
WEIGHT_MOVEMENT = 0.6    # Glint displacement
WEIGHT_STABILITY = 0.3   # Consistency over frames
WEIGHT_ASYMMETRY = 0.1   # Natural movement asymmetry

# Motion thresholds
MOTION_THRESHOLD = 1.5  # Minimum movement in pixels for realness

def compute_liveness_score(movement, stability, asymmetry):
    """Calculate weighted liveness score from movement factors."""
    norm_movement = min(movement / 5.0, 1.0)  # Normalize (5px max considered)
    norm_stability = max(1 - (stability / 3.0), 0.0)  # Lower stability = real (limit 3px)
    norm_asymmetry = min(asymmetry / 2.0, 1.0)  # Difference between eyes (max 2px)
    
    
    score = (WEIGHT_MOVEMENT * norm_movement +
             WEIGHT_STABILITY * norm_stability +
             WEIGHT_ASYMMETRY * norm_asymmetry)
             
    
    return round(score * 100, 2)  # Convert to percentage

def is_near_pupil(glint_center, eye_points):
    """Check if a detected glint is close to the pupil."""
    centroid = np.mean(eye_points, axis=0)  # Compute eye center
    eye_width = max(eye_points, key=lambda p: p[0])[0] - min(eye_points, key=lambda p: p[0])[0]
    threshold = 0.2 * eye_width  # Define threshold for glint proximity
    distance = np.linalg.norm(np.array(glint_center) - centroid)
    
    return distance < threshold

def detect_glints(img):
    global prev_gray, prev_glints

    results = {
        'glints_detected': 0,
        'faces_found': 0,
        'real_glints_count': 0,
        'fake_glints_count': 0,
        'glint_details': [],
        'decision': 'neutral',
        'processed_image': img.copy(),
        'real_glints_img': img.copy(),
        'fake_glints_img': img.copy(),
        'combined_glints_img': img.copy(),
        'glint_movements': [],  # To store real glint movements
        'liveness_score': 0  # To store liveness score
    }

    # Convert to RGB for Mediapipe
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_img)

    if not output.multi_face_landmarks:
        print("[DEBUG] No face detected")
        return results  # No face detected

    results['faces_found'] = 1  # Face found

    # Eye landmark indices from Mediapipe
    eye_landmarks = {
        'left_eye': [33, 133, 160, 144, 158, 153],
        'right_eye': [362, 263, 387, 373, 380, 385]
    }

    all_glints = []
    left_eye_glints = []
    right_eye_glints = []
    real_glints = []  # Only real glints for movement and liveness score
    glints_found = False  

    for eye_name, landmarks in eye_landmarks.items():
        eye_points = [(int(output.multi_face_landmarks[0].landmark[idx].x * img.shape[1]),
                       int(output.multi_face_landmarks[0].landmark[idx].y * img.shape[0])) for idx in landmarks]

        # Create mask for eye region
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(eye_points)], 255)
        eye_region = cv2.bitwise_and(img, img, mask=mask)

        # Convert to grayscale and apply thresholding
        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        gray_eye = cv2.equalizeHist(gray_eye)
        _, thresh = cv2.threshold(gray_eye, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.medianBlur(thresh, 5)

        # Find contours (potential glints)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            contour_area = cv2.contourArea(contour)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            center = (int(cx), int(cy))

            if is_near_pupil(center, eye_points):
                glints_found = True  

                if 2 < contour_area < 80:  # Real glints range
                    results['real_glints_count'] += 1
                    if eye_name == 'left_eye':
                        left_eye_glints.append(center)
                    else:
                        right_eye_glints.append(center)
                    cv2.circle(results['combined_glints_img'], center, int(radius), (0, 255, 0), 2)  # Green
                    real_glints.append(center)  # Add to real glints list
                elif contour_area > 80:  # Fake glints range
                    results['fake_glints_count'] += 1
                    cv2.circle(results['combined_glints_img'], center, int(radius), (0, 0, 255), 2)  # Red

                all_glints.append(center)
                results['glints_detected'] += 1
                

    if len(left_eye_glints) == 0 or len(right_eye_glints) == 0:
        print("[DEBUG] One eye missing real glints. No good light.")
        results['decision'] = "No good light"
        return results

    glints_np = np.array(real_glints, dtype=np.float32) if real_glints else None

    # Optical Flow Tracking (if previous frame exists)
    if prev_gray is not None and prev_glints is not None and glints_np is not None:
        new_glints, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), prev_glints, glints_np, **lk_params)
        
        # Track movements of real glints
        movement_sum = 0
        left_eye_movement = 0
        right_eye_movement = 0
        total_glints = 0

        for i, (new, old) in enumerate(zip(new_glints, prev_glints)):
            a, b = new.ravel()
            c, d = old.ravel()
            cv2.line(results['combined_glints_img'], (int(a), int(b)), (int(c), int(d)), (255, 255, 0), 2)  # Blue line
            cv2.circle(results['combined_glints_img'], (int(a), int(b)), 3, (0, 255, 255), -1)  # Yellow dots

            # Calculate movement
            movement = np.linalg.norm(new - old)
            movement_sum += movement

            # Calculate left-right eye glint movement
            if (a, b) in left_eye_glints:
                left_eye_movement += movement
            elif (a, b) in right_eye_glints:
                right_eye_movement += movement

            total_glints += 1
            print(f"[DEBUG] Glint {i}: Movement = {movement:.2f}")

        # Compute liveness score
        asymmetry = abs(left_eye_movement - right_eye_movement)
        stability = movement_sum / total_glints if total_glints > 0 else 0
        liveness_score = compute_liveness_score(movement_sum, stability, asymmetry)
        results['liveness_score'] = liveness_score

        prev_glints = new_glints
    else:
        prev_glints = glints_np

    prev_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Decision-making
    if results['real_glints_count'] == 0:
        results['decision'] = "No good light"
    elif results['real_glints_count'] > results['fake_glints_count']:
        results['decision'] = 'real'
    elif results['fake_glints_count'] > results['real_glints_count']:
        results['decision'] = 'fake'
    else:
        results['decision'] = 'neutral'

    return results
