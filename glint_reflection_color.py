# import cv2
# import numpy as np
# import mediapipe as mp

# def detect_reflections_color(img, reference_color=None):
#     """
#     Detect glints and reflections in the eye region for real vs. fake face analysis.
#     Enhancements include adaptive thresholding, refined color matching, and improved scoring.

#     Args:
#         img (numpy.ndarray): Input image in BGR format.
#         reference_color (tuple, optional): BGR values of the reference color being reflected.

#     Returns:
#         dict: Dictionary containing detection results and processed image.
#     """
#     processed_img = img.copy()
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
#     results = {
#         # 'glints_detected': 0,
#         'reflection_detected': 0,
#         # 'glint_details': [],
#         'reflection_details': [],
#         'processed_image': None,
#         'faces_found': 0,
#         # 'overall_score_glints': 1.0,
#         'overall_score_reflections': 1.0,
#         # 'real_glints_count': 0,
#         # 'fake_glints_count': 0,
#         'real_reflections_count': 0,
#         'fake_reflections_count': 0,
#         'color_match_score': 0.0,
#         'detected_colors': []
#     }

#     # Initialize MediaPipe Face Mesh
#     mp_face_mesh = mp.solutions.face_mesh
#     face_mesh = mp_face_mesh.FaceMesh(
#         static_image_mode=True,
#         max_num_faces=1,
#         min_detection_confidence=0.5
#     )

#     # Convert to RGB for MediaPipe
#     rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     mesh_results = face_mesh.process(rgb_image)

#     if mesh_results.multi_face_landmarks:
#         results['faces_found'] = len(mesh_results.multi_face_landmarks)
        
#         for face_landmarks in mesh_results.multi_face_landmarks:
#             left_eye_indices = [362, 385, 387, 263, 373, 380]
#             right_eye_indices = [33, 160, 158, 133, 153, 144]
            
#             for eye_indices in [left_eye_indices, right_eye_indices]:
#                 eye_points = [(int(face_landmarks.landmark[idx].x * img.shape[1]),
#                                int(face_landmarks.landmark[idx].y * img.shape[0])) 
#                               for idx in eye_indices]
                
#                 eye_points = np.array(eye_points)
#                 x, y, w, h = cv2.boundingRect(eye_points)
#                 eye_roi = gray[y:y+h, x:x+w]
#                 eye_roi_color = img[y:y+h, x:x+w]

#                 # Adaptive thresholding for better glint detection
#                 thresh = cv2.adaptiveThreshold(eye_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
#                                                cv2.THRESH_BINARY, 11, 2)
#                 contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#                 for contour in contours:
#                     contour_area = cv2.contourArea(contour)
#                     (cx, cy), radius = cv2.minEnclosingCircle(contour)
#                     center = (int(cx + x), int(cy + y))

#                     # Ensure the detected glint is inside the eye bounding box
#                     if x <= center[0] <= x + w and y <= center[1] <= y + h:
#                         if 2 < contour_area < 20:
#                             glint_color = cv2.mean(eye_roi_color[int(cy-radius):int(cy+radius), int(cx-radius):int(cx+radius)])[:3]
#                             results['detected_colors'].append(glint_color)

#                             if reference_color is not None:
#                                 color_diff = np.linalg.norm(np.array(glint_color) - np.array(reference_color))
#                                 color_match = 1 - min(color_diff / 441.67, 1.0)
#                                 results['color_match_score'] = max(results['color_match_score'], color_match)
#                                 color_indicator = (0, 255, 0) if color_match > 0.7 else (255, 165, 0)
#                             else:
#                                 color_indicator = (0, 255, 0)

#                             # cv2.circle(processed_img, center, int(radius), color_indicator, 2)
#                             # results['real_glints_count'] += 1
#                         # elif contour_area > 25:
#                         #     cv2.circle(processed_img, center, int(radius), (0, 0, 255), 2)
#                         #     results['fake_glints_count'] += 1

#                         # results['glints_detected'] += 1

#                 reflection_mask = cv2.inRange(eye_roi, 180, 255)
#                 reflection_area = np.sum(reflection_mask == 255)
                
#                 if reflection_area > 100:
#                     results['fake_reflections_count'] += 1
#                 else:
#                     results['real_reflections_count'] += 1

#                 results['reflection_detected'] += 1

#     # Scoring adjustments
#     # if results['glints_detected'] > 0:
#     #     fake_glints_penalty = np.log1p(results['fake_glints_count']) * 0.05
#     #     real_glints_bonus = np.log1p(results['real_glints_count']) * 0.02
#     #     results['overall_score_glints'] = max(0.2, 1 - fake_glints_penalty + real_glints_bonus)
    
#     if results['reflection_detected'] > 0:
#         fake_reflections_penalty = np.log1p(results['fake_reflections_count']) * 0.1
#         real_reflections_bonus = np.log1p(results['real_reflections_count']) * 0.03
#         results['overall_score_reflections'] = max(0.2, 1 - fake_reflections_penalty + real_reflections_bonus)

#     # if reference_color is not None and results['color_match_score'] > 0:
#     #     color_boost = results['color_match_score'] * 0.2
#     #     results['overall_score_glints'] = min(1.0, results['overall_score_glints'] + color_boost)
#     #     results['overall_score_reflections'] = min(1.0, results['overall_score_reflections'] + color_boost)

#     results['processed_image'] = processed_img
#     face_mesh.close()
#     return results

import cv2
import numpy as np
import mediapipe as mp

def detect_reflections_color(img, reference_color=None):
    """
    Detect glints and reflections in the eye region for real vs. fake face analysis.
    Enhancements include adaptive thresholding, refined color matching, and improved scoring.

    Args:
        img (numpy.ndarray): Input image in BGR format.
        reference_color (tuple, optional): BGR values of the reference color being reflected.

    Returns:
        dict: Dictionary containing detection results, processed images, and reflection details.
    """
    processed_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    results = {
        'reflection_detected': 0,
        'reflection_details': [],
        'processed_image': None,
        'faces_found': 0,
        'overall_score_reflections': 1.0,
        'real_reflections_count': 0,
        'fake_reflections_count': 0,
        'color_match_score': 0.0,
        'detected_colors': [],
        'reflection_image': None,
        'color_image': None,
        'combined_image': None
    }

    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        min_detection_confidence=0.5
    )

    # Convert to RGB for MediaPipe
    rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mesh_results = face_mesh.process(rgb_image)

    # Prepare separate images for reflection, color detection, and combined
    reflection_image = img.copy()
    color_image = img.copy()
    combined_image = img.copy()

    if mesh_results.multi_face_landmarks:
        results['faces_found'] = len(mesh_results.multi_face_landmarks)
        
        for face_landmarks in mesh_results.multi_face_landmarks:
            left_eye_indices = [362, 385, 387, 263, 373, 380]
            right_eye_indices = [33, 160, 158, 133, 153, 144]
            
            for eye_indices in [left_eye_indices, right_eye_indices]:
                eye_points = [(int(face_landmarks.landmark[idx].x * img.shape[1]), 
                               int(face_landmarks.landmark[idx].y * img.shape[0])) 
                              for idx in eye_indices]
                
                eye_points = np.array(eye_points)
                x, y, w, h = cv2.boundingRect(eye_points)
                eye_roi = gray[y:y+h, x:x+w]
                eye_roi_color = img[y:y+h, x:x+w]

                # Adaptive thresholding for better reflection detection
                thresh = cv2.adaptiveThreshold(eye_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, 11, 2)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for contour in contours:
                    contour_area = cv2.contourArea(contour)
                    (cx, cy), radius = cv2.minEnclosingCircle(contour)
                    center = (int(cx + x), int(cy + y))

                    # Ensure the detected glint is inside the eye bounding box
                    if x <= center[0] <= x + w and y <= center[1] <= y + h:
                        if 2 < contour_area < 20:
                            glint_color = cv2.mean(eye_roi_color[int(cy-radius):int(cy+radius), int(cx-radius):int(cx+radius)])[:3]
                            results['detected_colors'].append(glint_color)

                            if reference_color is not None:
                                color_diff = np.linalg.norm(np.array(glint_color) - np.array(reference_color))
                                color_match = 1 - min(color_diff / 441.67, 1.0)
                                results['color_match_score'] = max(results['color_match_score'], color_match)
                                color_indicator = (0, 255, 0) if color_match > 0.7 else (255, 165, 0)
                            else:
                                color_indicator = (0, 255, 0)
                            # Highlight the detected glint in color image
                            color_image = cv2.circle(color_image, (center), 2, color_indicator, -1)

                # Detect reflections
                reflection_mask = cv2.inRange(eye_roi, 180, 255)
                reflection_area = np.sum(reflection_mask == 255)
                
                if reflection_area > 100:
                    results['fake_reflections_count'] += 1
                    results['reflection_detected'] += 1
                else:
                    results['real_reflections_count'] += 1
                    results['reflection_detected'] += 1

                # Add reflections to the reflection image
                if reflection_area > 100:
                    reflection_type = 'fake'
                    color_indicator = (0, 0, 255)  # Red for fake reflection
                else:
                    reflection_type = 'real'
                    color_indicator = (0, 255, 0)  # Green for real reflection

                contours, _ = cv2.findContours(reflection_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    contour_area = cv2.contourArea(contour)
                    (cx, cy), radius = cv2.minEnclosingCircle(contour)
                    center = (int(cx + x), int(cy + y))

                    if 10 < contour_area < 200:  # Threshold to avoid small noise areas
                        # Draw the circle around reflection in the reflection image
                        cv2.circle(reflection_image, center, int(radius), color_indicator, 2)
                        results['reflection_details'].append({
                            'type': reflection_type,
                            'center': center,
                            'radius': radius,
                            'area': contour_area
                        })

                # Add reflection markers to the combined image (both reflection and detected color)
                combined_image = cv2.circle(combined_image, center, int(radius), color_indicator, 2)

        # Scoring adjustments based on reflections
        # if results['reflection_detected'] > 0:
        #     fake_reflections_penalty = np.log1p(results['fake_reflections_count']) * 0.1
        #     real_reflections_bonus = np.log1p(results['real_reflections_count']) * 0.03
        #     print(fake_reflections_penalty, real_reflections_bonus)
        #     results['overall_score_reflections'] = max(0.2, 1 - fake_reflections_penalty + real_reflections_bonus)
        if results['fake_reflections_count'] > 0:
             fake_reflections_penalty = np.log1p(results['fake_reflections_count']) * 0.4
             if results['fake_reflections_count'] > 1:
              fake_reflections_penalty += (results['fake_reflections_count'] - 1) * 0.1
        else:
          fake_reflections_penalty = 0  # Default to 0 if no fake reflections are detected

# Real Reflections Bonus (logarithmic scaling with an additional bonus for higher counts)
        if results['real_reflections_count'] > 0:
            real_reflections_bonus = np.log1p(results['real_reflections_count']) * 0.1
            if results['real_reflections_count'] > 1:
             real_reflections_bonus += (results['real_reflections_count'] - 1) * 0.05
        else:
         real_reflections_bonus = 0  # Default to 0 if no real reflections are detected


    #     if results['fake_reflections_count'] > 0 and results['real_reflections_count'] > 0:
    # # Fake reflections penalty (logarithmic scaling with an additional penalty for higher counts)
    #         fake_reflections_penalty = np.log1p(results['fake_reflections_count']) * 0.4
    #         if results['fake_reflections_count'] > 1:
    #           fake_reflections_penalty += (results['fake_reflections_count'] - 1) * 0.1
    
    # # Real reflections bonus (logarithmic scaling with an additional bonus for higher counts)
    #         real_reflections_bonus = np.log1p(results['real_reflections_count']) * 0.1
    #         if results['real_reflections_count'] > 1:
    #          real_reflections_bonus += (results['real_reflections_count'] - 1) * 0.05
    
    # Final score calculation, balancing penalty and bonus
        results['overall_score_reflections'] = max(0.2, 1 - fake_reflections_penalty + real_reflections_bonus)

    # Add all results to the dictionary
    results['processed_image'] = processed_img
    results['reflection_image'] = reflection_image
    results['color_image'] = color_image
    results['combined_image'] = combined_image

    face_mesh.close()
    return results