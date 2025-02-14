# import cv2
# import numpy as np

# # Load the face and eye detectors
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# def detect_glints_and_reflections(image_path):
#     """
#     Detect glints, specular reflections, and perform skin texture analysis to detect spoof or real faces.
#     """
#     # Read the image
#     img = cv2.imread(image_path)
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Detect faces
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

#     glints_detected = False
#     reflection_detected = False

#     for (x, y, w, h) in faces:
#         # Detect eyes within the face region
#         face_roi = gray[y:y + h, x:x + w]
#         eyes = eye_cascade.detectMultiScale(face_roi)

#         for (ex, ey, ew, eh) in eyes:
#             eye_roi = face_roi[ey:ey + eh, ex:ex + ew]

#             # Enhance bright spots (glints)
#             _, thresh = cv2.threshold(eye_roi, 200, 255, cv2.THRESH_BINARY)
#             thresh = cv2.medianBlur(thresh, 5)

#             # Find contours (potential glints)
#             contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#             for contour in contours:
#                 # Filter by size to identify potential glints
#                 if 2 < cv2.contourArea(contour) < 20:  # Adjust based on your setup
#                     (cx, cy), radius = cv2.minEnclosingCircle(contour)
#                     center = (int(cx + ex + x), int(cy + ey + y))  # Offset by face/eye ROI
#                     print(f"Glint Detected: Contour Area = {cv2.contourArea(contour):.2f}, Center = {center}, Radius = {radius:.2f}")
#                     cv2.circle(img, center, int(radius), (0, 255, 0), 2)
#                     glints_detected = True

#         # Analyze Specular Reflections on forehead, cheeks, and nose
#         reflection_roi = gray[y:y + h, x:x + w]
#         reflection_mask = cv2.inRange(reflection_roi, 180, 255)  # Bright regions (specular reflections)
#         reflection_regions = cv2.bitwise_and(reflection_roi, reflection_roi, mask=reflection_mask)

#         # Ensure reflection_regions has the same shape and channels as the face region
#         if reflection_regions.shape != img[y:y + h, x:x + w].shape[:2]:
#             reflection_regions = cv2.resize(reflection_regions, (w, h))  # Resize to match

#         # If reflection_regions is single-channel, convert to 3-channel by duplicating the values
#         if len(reflection_regions.shape) == 2:
#             reflection_regions = cv2.cvtColor(reflection_regions, cv2.COLOR_GRAY2BGR)

#         # Highlight specular reflections (bright spots) in the facial region
#         if np.any(reflection_regions):
#             reflection_detected = True
#             print(f"Reflection Detected: Intensity Range = 180 to 255")
#             img[y:y + h, x:x + w] = cv2.addWeighted(img[y:y + h, x:x + w], 0.7, reflection_regions, 0.3, 0)

#     # Show the result with detected glints, reflections
#     if glints_detected:
#         print(f"Glints Detected in {image_path}")
#     else:
#         print(f"No glints detected in {image_path}")

#     if reflection_detected:
#         print(f"Reflections Detected in {image_path}")
#     else:
#         print(f"No reflections detected in {image_path}")

#     # Simulate face classification (You can replace this with actual LBP model)
#     # For now, assume Real face classification for demonstration
#     face_classification = "Real"  # Replace with actual classification logic
#     print(f"Face Classification: {face_classification}")

#     cv2.imshow('Detection Results', img)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()

# # Example usage
# image_path = "captured_fake.jpg"  # Replace with the correct path to your image
# detect_glints_and_reflections(image_path)


# import cv2
# import numpy as np
# # Load the face and eye detectors
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


# def detect_glints_and_reflections(img):
#     """
#     Detect glints, specular reflections, and perform skin texture analysis to detect spoof or real faces.
    
#     Args:
#         img: numpy.ndarray - Input image in BGR format
        
#     Returns:
#         dict: Dictionary containing detection results and processed image
#     """
#     # Create a copy of the image for processing
#     processed_img = img.copy()
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
#     # Initialize results dictionary
#     results = {
#         'glints_detected': False,
#         'reflection_detected': False,
#         'face_classification': None,
#         'glint_details': [],
#         'reflection_details': [],
#         'processed_image': None,
#         'faces_found': 0
#     }
    
#     # Detect faces
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
#     results['faces_found'] = len(faces)
    
#     for (x, y, w, h) in faces:
#         # Detect eyes within the face region
#         face_roi = gray[y:y + h, x:x + w]
#         eyes = eye_cascade.detectMultiScale(face_roi)
        
#         # Process eyes for glints
#         for (ex, ey, ew, eh) in eyes:
#             eye_roi = face_roi[ey:ey + eh, ex:ex + ew]
            
#             # Enhance bright spots (glints)
#             _, thresh = cv2.threshold(eye_roi, 200, 255, cv2.THRESH_BINARY)
#             thresh = cv2.medianBlur(thresh, 5)
            
#             # Find contours (potential glints)
#             contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
#             for contour in contours:
#                 # Filter by size to identify potential glints
#                 if 2 < cv2.contourArea(contour) < 20:  # Adjust based on your setup
#                     (cx, cy), radius = cv2.minEnclosingCircle(contour)
#                     center = (int(cx + ex + x), int(cy + ey + y))  # Offset by face/eye ROI
                    
#                     # Store glint details
#                     glint_info = {
#                         'area': cv2.contourArea(contour),
#                         'center': center,
#                         'radius': radius
#                     }
#                     print(glint_info)
#                     results['glint_details'].append(glint_info)
                    
#                     # Mark glint on processed image
#                     cv2.circle(processed_img, center, int(radius), (0, 255, 0), 2)
#                     results['glints_detected'] = True
        
#         # Analyze Specular Reflections
#         reflection_roi = gray[y:y + h, x:x + w]
#         reflection_mask = cv2.inRange(reflection_roi, 180, 255)
#         reflection_regions = cv2.bitwise_and(reflection_roi, reflection_roi, mask=reflection_mask)
        
#         # Process reflection regions
#         if reflection_regions.shape != processed_img[y:y + h, x:x + w].shape[:2]:
#             reflection_regions = cv2.resize(reflection_regions, (w, h))
        
#         if len(reflection_regions.shape) == 2:
#             reflection_regions = cv2.cvtColor(reflection_regions, cv2.COLOR_GRAY2BGR)
        
#         # Check for reflections
#         if np.any(reflection_regions):
#             results['reflection_detected'] = True
#             results['reflection_details'].append({
#                 'region': (x, y, w, h),
#                 'intensity_range': (180, 255)
#             })
#             processed_img[y:y + h, x:x + w] = cv2.addWeighted(
#                 processed_img[y:y + h, x:x + w], 0.7, 
#                 reflection_regions, 0.3, 0
#             )
    
#     # Set face classification (replace with actual classification logic)
#     results['face_classification'] = "Real"
    
#     # Store processed image
#     results['processed_image'] = processed_img
    
#     # Print results (can be disabled if not needed)
#     print(f"Faces found: {results['faces_found']}")
#     if results['glints_detected']:
#         print(f"Glints Detected: {len(results['glint_details'])} found")
#     else:
#         print("No glints detected")
    
#     if results['reflection_detected']:
#         print(f"Reflections Detected: {len(results['reflection_details'])} regions")
#     else:
#         print("No reflections detected")
    
#     print(f"Face Classification: {results['face_classification']}")
    
#     return results





import cv2
import numpy as np

def detect_glints_and_reflections(img, reflected_color=(255, 255, 255)):
    """
    Detect glints and specular reflections to analyze the image for real or fake faces.

    Args:
        img: numpy.ndarray - Input image in BGR format

    Returns:
        dict: Dictionary containing detection results and processed image
    """
    processed_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    results = {
        'glints_detected': 0,
        'reflection_detected': 0,
        'glint_details': [],
        'reflection_details': [],
        'processed_image': None,
        'faces_found': 0,
        'overall_score_glints': 0.0,
        'overall_score_reflections': 0.0,
        'real_glints_count': 0,  # Real glints count
        'fake_glints_count': 0,   # Fake glints count
        'real_reflections_count': 0,  # Real reflections count
        'fake_reflections_count': 0   # Fake reflections count
    }

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    results['faces_found'] = len(faces)

    glint_areas = []
    reflection_areas = []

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

                if 2 < contour_area < 15:  # Small glints in eyes (real)
                    glint_areas.append(contour_area)
                    cv2.circle(processed_img, center, int(radius), (0, 255, 0), 2)  # Green for real
                    results['real_glints_count'] += 1  # Count real glints
                elif contour_area > 20:  # Large glints (fake)
                    glint_areas.append(contour_area)
                    cv2.circle(processed_img, center, int(radius), (0, 0, 255), 2)  # Red for fake
                    results['fake_glints_count'] += 1  # Count fake glints

                results['glints_detected'] += 1

        # Detect large glints outside the eye region
        _, larger_thresh = cv2.threshold(face_roi, 200, 255, cv2.THRESH_BINARY)
        larger_thresh = cv2.medianBlur(larger_thresh, 5)
        larger_contours, _ = cv2.findContours(larger_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in larger_contours:
            contour_area = cv2.contourArea(contour)
            if contour_area > 40:  # Large glints outside eyes (fake)
                glint_areas.append(contour_area)
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                center = (int(cx + x), int(cy + y))
                cv2.circle(processed_img, center, int(radius), (0, 0, 255), 2)  # Red for fake
                results['fake_glints_count'] += 1  # Count fake glints
                results['glints_detected'] += 1

        # Analyze reflections
        reflection_mask = cv2.inRange(face_roi, 200, 255)  # Fake face (strong reflections)
        reflection_mask_real = cv2.inRange(face_roi, 170, 240)  # Real face (subtle reflections)

        reflection_regions_fake = cv2.bitwise_and(face_roi, face_roi, mask=reflection_mask)
        reflection_regions_real = cv2.bitwise_and(face_roi, face_roi, mask=reflection_mask_real)

        # Count real and fake reflections based on area
        reflection_area_fake = np.sum(reflection_mask == 255)
        reflection_area_real = np.sum(reflection_mask_real == 255)

        if reflection_area_fake > reflection_area_real:
            results['fake_reflections_count'] += 1  # Count fake reflections
        elif reflection_area_real > reflection_area_fake:
            results['real_reflections_count'] += 1  # Count real reflections

        # Ensure correct size before blending
        reflection_regions = reflection_regions_fake if reflection_area_fake > reflection_area_real else reflection_regions_real
        reflection_regions_resized = cv2.resize(reflection_regions, (w, h))

        if len(reflection_regions_resized.shape) == 2:
            reflection_regions_resized = cv2.cvtColor(reflection_regions_resized, cv2.COLOR_GRAY2BGR)

        # Check if dimensions match before applying addWeighted
        if processed_img[y:y + h, x:x + w].shape == reflection_regions_resized.shape:
            processed_img[y:y + h, x:x + w] = cv2.addWeighted(
                processed_img[y:y + h, x:x + w], 0.7, reflection_regions_resized, 0.3, 0
            )
            results['reflection_detected'] += 1
        else:
            print(f"Size mismatch: processed_img[{y}:{y+h}, {x}:{x+w}] vs reflection_regions {reflection_regions_resized.shape}")

        reflection_areas.append(max(reflection_area_fake, reflection_area_real))

    # Calculate Glint Score (Ensure between 0 and 1)
    if results['real_glints_count'] == 0 and results['fake_glints_count'] == 0:
        results['overall_score_glints'] = 1.0  # No glints = Likely real
    else:
        fake_glints_factor = results['fake_glints_count'] * 0.05  # Each fake glint reduces score by 0.05
        real_glints_factor = results['real_glints_count'] * 0.02  # Real glints slightly reduce score by 0.02
        total_glints_score = max(0.0, min(1.0, 1 - fake_glints_factor - real_glints_factor))
        results['overall_score_glints'] = total_glints_score

    # Calculate Reflection Score (Ensure between 0 and 1)
    if results['real_reflections_count'] == 0 and results['fake_reflections_count'] == 0:
        results['overall_score_reflections'] = 1.0  # No reflections = Likely real
    else:
        fake_reflections_factor = results['fake_reflections_count'] * 0.1  # Each fake reflection reduces score by 0.1
        real_reflections_factor = results['real_reflections_count'] * 0.03  # Real reflections slightly reduce score by 0.03
        total_reflections_score = max(0.0, min(1.0, 1 - fake_reflections_factor - real_reflections_factor))
        results['overall_score_reflections'] = total_reflections_score

    # Store the processed image
    results['processed_image'] = processed_img

    return results

