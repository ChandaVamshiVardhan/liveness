# import cv2
# import numpy as np

# def detects_glints(img):
#     """
#     Detect glints and specular reflections to analyze the image for real or fake faces.
#     Args:
#         img: numpy.ndarray - Input image in BGR format
#     Returns:
#         dict: Dictionary containing detection results and processed images
#     """
#     processed_img = img.copy()
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Dictionary to store the results and processed images
#     results = {
#         'glints_detected': 0,
#         # 'reflection_detected': 0,
#         'processed_image': None,
#         'real_glints_img': None,
#         'fake_glints_img': None,
#         # 'reflections_img': None,
#         'faces_found': 0,
#         'overall_score_glints': 0.0,
#         # 'overall_score_reflections': 0.0,
#         'real_glints_count': 0,  # Real glints count
#         'fake_glints_count': 0,   # Fake glints count
#         # 'real_reflections_count': 0,  # Real reflections count
#         # 'fake_reflections_count': 0   # Fake reflections count
#     }

#     face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#     eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
#     results['faces_found'] = len(faces)

#     glint_areas = []
#     reflection_areas = []

#     # Initialize frames for glints and reflections
#     real_glints_frame = img.copy()
#     fake_glints_frame = img.copy()
#     # reflections_frame = img.copy()

#     for (x, y, w, h) in faces:
#         face_roi = gray[y:y + h, x:x + w]
#         eyes = eye_cascade.detectMultiScale(face_roi)

#         # Detect glints in eyes
#         for (ex, ey, ew, eh) in eyes:
#             eye_roi = face_roi[ey:ey + eh, ex:ex + ew]
#             _, thresh = cv2.threshold(eye_roi, 200, 255, cv2.THRESH_BINARY)
#             thresh = cv2.medianBlur(thresh, 5)
#             contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#             for contour in contours:
#                 contour_area = cv2.contourArea(contour)
#                 (cx, cy), radius = cv2.minEnclosingCircle(contour)
#                 center = (int(cx + ex + x), int(cy + ey + y))

#                 if 2 < contour_area < 15:  # Small glints in eyes (real)
#                     cv2.circle(real_glints_frame, center, int(radius), (0, 0, 255), 2)  # Green for real
#                     results['real_glints_count'] += 1  # Count real glints
#                 elif contour_area > 20:  # Large glints (fake)
#                     cv2.circle(fake_glints_frame, center, int(radius), (0, 0, 255), 2)  # Red for fake
#                     results['fake_glints_count'] += 1  # Count fake glints

#                 results['glints_detected'] += 1

#         # Detect large glints outside the eye region
#         _, larger_thresh = cv2.threshold(face_roi, 200, 255, cv2.THRESH_BINARY)
#         larger_thresh = cv2.medianBlur(larger_thresh, 5)
#         larger_contours, _ = cv2.findContours(larger_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#         for contour in larger_contours:
#             contour_area = cv2.contourArea(contour)
#             if contour_area > 40:  # Large glints outside eyes (fake)
#                 (cx, cy), radius = cv2.minEnclosingCircle(contour)
#                 center = (int(cx + x), int(cy + y))
#                 cv2.circle(fake_glints_frame, center, int(radius), (0, 0, 255), 2)  # Red for fake
#                 results['fake_glints_count'] += 1  # Count fake glints
#                 results['glints_detected'] += 1

#         # Analyze reflections
#         # reflection_mask = cv2.inRange(face_roi, 200, 255)  # Fake face (strong reflections)
#         # reflection_mask_real = cv2.inRange(face_roi, 170, 240)  # Real face (subtle reflections)

#         # reflection_regions_fake = cv2.bitwise_and(face_roi, face_roi, mask=reflection_mask)
#         # reflection_regions_real = cv2.bitwise_and(face_roi, face_roi, mask=reflection_mask_real)

#         # # Count real and fake reflections based on area
#         # reflection_area_fake = np.sum(reflection_mask == 255)
#         # reflection_area_real = np.sum(reflection_mask_real == 255)

#         # if reflection_area_fake > reflection_area_real:
#         #     cv2.rectangle(reflections_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)  # Fake reflections
#         #     results['fake_reflections_count'] += 1  # Count fake reflections
#         # elif reflection_area_real > reflection_area_fake:
#         #     cv2.rectangle(reflections_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Real reflections
#         #     results['real_reflections_count'] += 1  # Count real reflections

#         # results['reflection_detected'] += 1

#     # Store the individual frames for glints and reflections
#     results['real_glints_img'] = real_glints_frame
#     results['fake_glints_img'] = fake_glints_frame
#     # results['reflections_img'] = reflections_frame

#     # Calculate Glint Score (Ensure between 0 and 1)
#     if results['real_glints_count'] == 0 and results['fake_glints_count'] == 0:
#         results['overall_score_glints'] = 1.0  # No glints = Likely real
#     else:
#         fake_glints_factor = results['fake_glints_count'] * 0.05  # Each fake glint reduces score by 0.05
#         real_glints_factor = results['real_glints_count'] * 0.02  # Real glints slightly reduce score by 0.02
#         total_glints_score = max(0.0, min(1.0, 1 - fake_glints_factor - real_glints_factor))
#         results['overall_score_glints'] = total_glints_score

#     # Calculate Reflection Score (Ensure between 0 and 1)
#     # if results['real_reflections_count'] == 0 and results['fake_reflections_count'] == 0:
#     #     results['overall_score_reflections'] = 1.0  # No reflections = Likely real
#     # else:
#     #     fake_reflections_factor = results['fake_reflections_count'] * 0.1  # Each fake reflection reduces score by 0.1
#     #     real_reflections_factor = results['real_reflections_count'] * 0.03  # Real reflections slightly reduce score by 0.03
#     #     total_reflections_score = max(0.0, min(1.0, 1 - fake_reflections_factor - real_reflections_factor))
#     #     results['overall_score_reflections'] = total_reflections_score

#     # Store the processed image
#     results['processed_image'] = processed_img

#     return results

import cv2
import numpy as np
import matplotlib.pyplot as plt

def detects_glints(img):
    """
    Detect glints and specular reflections to analyze the image for real or fake faces.
    Args:
        img: numpy.ndarray - Input image in BGR format
    Returns:
        dict: Dictionary containing detection results and processed images
    """
    processed_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Dictionary to store the results and processed images
    results = {
        'glints_detected': 0,
        'processed_image': None,
        'real_glints_img': None,
        'fake_glints_img': None,
        'faces_found': 0,
        'overall_score_glints': 0.0,
        'real_glints_count': 0,  # Real glints count
        'fake_glints_count': 0,   # Fake glints count
        'glint_details': []
    }

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    results['faces_found'] = len(faces)

    glint_areas = []
    
    # Initialize frames for glints
    glints_highlighted_frame = img.copy()
    fake_glints_frame = img.copy()  # Frame for fake glints

    for (x, y, w, h) in faces:
        face_roi = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(face_roi)

        # Detect glints in eyes
        for (ex, ey, ew, eh) in eyes:
            eye_roi = face_roi[ey:ey + eh, ex:ex + ew]
            _, thresh = cv2.threshold(eye_roi, 200, 255, cv2.THRESH_BINARY)
            thresh = cv2.medianBlur(thresh, 5)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                contour_area = cv2.contourArea(contour)
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                center = (int(cx + ex + x), int(cy + ey + y))

                if 2 < contour_area < 20:  # Small glints in eyes (real)
                    cv2.circle(glints_highlighted_frame, center, int(radius), (0, 255, 0), 2)  # Green for real
                    results['real_glints_count'] += 1  # Count real glints
                    results['glint_details'].append({
                        'type': 'real',
                        'position': (center[0], center[1]),
                        'radius': radius,
                        'contour_area': contour_area
                    })
                elif contour_area > 20:  # Large glints (fake)
                    cv2.circle(fake_glints_frame, center, int(radius), (0, 0, 255), 2)  # Red for fake
                    results['fake_glints_count'] += 1  # Count fake glints
                    results['glint_details'].append({
                        'type': 'fake',
                        'position': (center[0], center[1]),
                        'radius': radius,
                        'contour_area': contour_area
                    })

                results['glints_detected'] += 1

        # # Detect larger glints outside the eye region
        # _, larger_thresh = cv2.threshold(face_roi, 200, 255, cv2.THRESH_BINARY)
        # larger_thresh = cv2.medianBlur(larger_thresh, 5)
        # larger_contours, _ = cv2.findContours(larger_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # for contour in larger_contours:
        #     contour_area = cv2.contourArea(contour)
        #     if contour_area > 40:  # Large glints outside eyes (fake)
        #         (cx, cy), radius = cv2.minEnclosingCircle(contour)
        #         center = (int(cx + x), int(cy + y))
        #         cv2.circle(fake_glints_frame, center, int(radius), (0, 0, 255), 2)  # Red for fake
        #         results['fake_glints_count'] += 1  # Count fake glints
        #         results['glint_details'].append({
        #             'type': 'fake',
        #             'position': (center[0], center[1]),
        #             'radius': radius,
        #             'contour_area': contour_area
        #         })
        #         results['glints_detected'] += 1

    # Store the individual frames for real and fake glints
    results['real_glints_img'] = glints_highlighted_frame
    results['fake_glints_img'] = fake_glints_frame  # Store fake glints image

    # Calculate Glint Score (Ensure between 0 and 1)
    if results['real_glints_count'] == 0 and results['fake_glints_count'] == 0:
        results['overall_score_glints'] = 1.0  # No glints = Likely real
    else:
        fake_glints_factor = results['fake_glints_count'] * 0.05  # Each fake glint reduces score by 0.05
        real_glints_factor = results['real_glints_count'] * 0.02  # Real glints slightly reduce score by 0.02
        total_glints_score = max(0.0, min(1.0, 1 - fake_glints_factor - real_glints_factor))
        results['overall_score_glints'] = total_glints_score

    # Store the processed image
    results['processed_image'] = processed_img

    return results
