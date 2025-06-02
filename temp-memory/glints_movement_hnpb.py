import cv2
import numpy as np
import mediapipe as mp

class GlintDetector:
    def __init__(self):
        # Initialize Mediapipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False, 
            max_num_faces=1, 
            refine_landmarks=True
        )
        
        # Optical Flow parameters (Lucas-Kanade)
        self.lk_params = dict(
            winSize=(15, 15), 
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Liveness scoring weights
        self.WEIGHT_MOVEMENT = 0.6
        self.WEIGHT_STABILITY = 0.3
        self.WEIGHT_ASYMMETRY = 0.1
        
        # Blink detection parameters
        self.EAR_THRESHOLD = 0.21
        self.CONSEC_FRAMES = 2

    def is_near_pupil(self, glint_center, eye_points):
        centroid = np.mean(eye_points, axis=0)
        eye_width = max(eye_points, key=lambda p: p[0])[0] - min(eye_points, key=lambda p: p[0])[0]
        threshold = 0.2 * eye_width
        return np.linalg.norm(np.array(glint_center) - centroid) < threshold

    def compute_liveness_score(self, movement, stability, asymmetry):
        norm_movement = min(movement / 5.0, 1.0)
        norm_stability = max(1 - (stability / 3.0), 0.0)
        norm_asymmetry = min(asymmetry / 2.0, 1.0)
        score = (self.WEIGHT_MOVEMENT * norm_movement +
                 self.WEIGHT_STABILITY * norm_stability +
                 self.WEIGHT_ASYMMETRY * norm_asymmetry)
        return round(score * 100, 2)

    def calculate_ear(self, eye_points):
        p1, p2, p3, p4, p5, p6 = eye_points
        vertical1 = np.linalg.norm(np.array(p2) - np.array(p6))
        vertical2 = np.linalg.norm(np.array(p3) - np.array(p5))
        horizontal = np.linalg.norm(np.array(p1) - np.array(p4))
        print(f"Vertical distances: {vertical1:.3f}, {vertical2:.3f}; Horizontal: {horizontal:.3f}")
        ear = (vertical1 + vertical2) / (2.0 * horizontal)
        return ear

    def detect_glints_movement(self, img, prev_gray=None, prev_real_glints=None, prev_eye_centers=None, movement_history=None, blink_counter=0, total_blinks=0):
        results = {
            'glints_detected': 0,
            'faces_found': 0,
            'real_glints_count': 0,
            'fake_glints_count': 0,
            'glint_movements': [],
            'liveness_score': 0,
            'decision': 'neutral',
            'processed_image': img.copy(),
            'real_glints_img': img.copy(),
            'fake_glints_img': img.copy(),
            'combined_glints_img': img.copy(),
            'blink_detected': False,
            'blink_count': total_blinks,
            'next_state': {
                'prev_gray': None,
                'prev_real_glints': None,
                'prev_eye_centers': None,
                'movement_history': [],
                'blink_counter': 0,
                'total_blinks': total_blinks
            }
        }

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        output = self.face_mesh.process(rgb_img)

        if not output.multi_face_landmarks:
            print("[DEBUG] No face detected")
            return results

        results['faces_found'] = 1

        eye_landmarks = {
            'left_eye': [33, 160, 158, 133, 153, 144],
            'right_eye': [362, 385, 387, 263, 373, 380]
        }

        all_real_glints = []
        left_real_glints = []
        right_real_glints = []
        current_eye_centers = []

        left_ear, right_ear = 1.0, 1.0  # default non-blinking

        for eye_name, landmarks in eye_landmarks.items():
            eye_points = [(int(output.multi_face_landmarks[0].landmark[idx].x * img.shape[1]),
                           int(output.multi_face_landmarks[0].landmark[idx].y * img.shape[0])) for idx in landmarks]

            if len(eye_points) == 6:
                ear = self.calculate_ear(eye_points)
                if eye_name == 'left_eye':
                    left_ear = ear
                else:
                    right_ear = ear

            eye_center = (int(np.mean([pt[0] for pt in eye_points])), int(np.mean([pt[1] for pt in eye_points])))
            current_eye_centers.append(eye_center)

            x, y, w, h = cv2.boundingRect(np.array(eye_points))
            eye_roi = img[y:y+h, x:x+w]
            eye_points_roi = [(pt[0] - x, pt[1] - y) for pt in eye_points]

            mask = np.zeros(eye_roi.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(eye_points_roi)], 255)
            eye_region = cv2.bitwise_and(eye_roi, eye_roi, mask=mask)

            gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
            gray_eye = cv2.equalizeHist(gray_eye)
            _, thresh = cv2.threshold(gray_eye, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = cv2.medianBlur(thresh, 5)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                contour_area = cv2.contourArea(contour)
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                center_roi = (int(cx), int(cy))
                center_full = (center_roi[0] + x, center_roi[1] + y)

                if self.is_near_pupil(center_full, eye_points):
                    if 2 < contour_area < 80:
                        results['real_glints_count'] += 1
                        if eye_name == 'left_eye':
                            left_real_glints.append(center_full)
                        else:
                            right_real_glints.append(center_full)
                        cv2.circle(results['combined_glints_img'], center_full, int(radius), (0, 255, 0), 2)
                    elif contour_area > 80:
                        results['fake_glints_count'] += 1
                        cv2.circle(results['combined_glints_img'], center_full, int(radius), (0, 0, 255), 2)

                    all_real_glints.append(center_full)
                    results['glints_detected'] += 1

        # Blink Counting
        if left_ear < self.EAR_THRESHOLD and right_ear < self.EAR_THRESHOLD:
            blink_counter += 1
        else:
            if blink_counter >= self.CONSEC_FRAMES:
                total_blinks += 1
                results['blink_detected'] = True
            blink_counter = 0
        results['blink_count'] = total_blinks
        print(f"Blink counter: {blink_counter}, Total blinks: {total_blinks}, Left EAR: {left_ear:.3f}, Right EAR: {right_ear:.3f}")

        if left_ear < self.EAR_THRESHOLD and right_ear < self.EAR_THRESHOLD:
            results['decision'] = "Blink detected – skipped"
            results['next_state'].update({
                'prev_gray': cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                'blink_counter': blink_counter,
                'total_blinks': total_blinks
            })
            return results

        if len(left_real_glints) == 0 and len(right_real_glints) == 0:
            results['decision'] = "No good light"
            return results

        real_glints_np = np.array(all_real_glints, dtype=np.float32) if all_real_glints else None

        if (prev_gray is not None and
            prev_real_glints is not None and
            prev_eye_centers is not None and
            real_glints_np is not None):

            gray_current = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            new_glints, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray_current, 
                prev_real_glints, real_glints_np, 
                **self.lk_params
            )

            head_movement = np.array([0.0, 0.0])
            if len(current_eye_centers) == len(prev_eye_centers):
                eye_displacements = [np.array(curr) - np.array(prev)
                                     for curr, prev in zip(current_eye_centers, prev_eye_centers)]
                head_movement = np.mean(eye_displacements, axis=0)

            valid_glint_movements = []
            for i, (new, old) in enumerate(zip(new_glints, prev_real_glints)):
                if i >= len(real_glints_np):
                    continue
                raw_move = new - old
                compensated_move = raw_move - head_movement
                valid_glint_movements.append(np.linalg.norm(compensated_move))

                a, b = new.ravel()
                c, d = old.ravel()
                cv2.line(results['combined_glints_img'], (int(a), int(b)), (int(c), int(d)), (255, 255, 0), 2)
                cv2.circle(results['combined_glints_img'], (int(a), int(b)), 3, (0, 255, 255), -1)

            avg_movement = np.mean(valid_glint_movements) if valid_glint_movements else 0
            
            # Update movement history
            if movement_history is None:
                movement_history = []
            movement_history.append(avg_movement)
            if len(movement_history) > 10:
                movement_history.pop(0)

            movement_variance = np.var(movement_history)

            left_count = len(left_real_glints)
            left_movements = valid_glint_movements[:left_count]
            right_movements = valid_glint_movements[left_count:]
            left_avg = np.mean(left_movements) if left_movements else 0
            right_avg = np.mean(right_movements) if right_movements else 0
            asymmetry = abs(left_avg - right_avg)

            liveness_score = self.compute_liveness_score(avg_movement, movement_variance, asymmetry)
            results['liveness_score'] = liveness_score
            results['decision'] = "Liveness: {:.2f}%".format(liveness_score) if liveness_score > 40 else "Spoof Detected"

            results['next_state'].update({
                'prev_gray': gray_current,
                'prev_real_glints': new_glints,
                'prev_eye_centers': current_eye_centers,
                'movement_history': movement_history,
                'blink_counter': blink_counter,
                'total_blinks': total_blinks
            })
        else:
            results['next_state'].update({
                'prev_gray': cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                'prev_real_glints': real_glints_np,
                'prev_eye_centers': current_eye_centers,
                'movement_history': [],
                'blink_counter': blink_counter,
                'total_blinks': total_blinks
            })

        return results

# Create a global instance for backward compatibility
detector = GlintDetector()
detect_glints_movement = detector.detect_glints_movement
 