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


import cv2
import numpy as np
# Load the face and eye detectors
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def detect_glints_and_reflections(img):
    """
    Detect glints, specular reflections, and perform skin texture analysis to detect spoof or real faces.
    
    Args:
        img: numpy.ndarray - Input image in BGR format
        
    Returns:
        dict: Dictionary containing detection results and processed image
    """
    # Create a copy of the image for processing
    processed_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Initialize results dictionary
    results = {
        'glints_detected': False,
        'reflection_detected': False,
        'face_classification': None,
        'glint_details': [],
        'reflection_details': [],
        'processed_image': None,
        'faces_found': 0
    }
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    results['faces_found'] = len(faces)
    
    for (x, y, w, h) in faces:
        # Detect eyes within the face region
        face_roi = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(face_roi)
        
        # Process eyes for glints
        for (ex, ey, ew, eh) in eyes:
            eye_roi = face_roi[ey:ey + eh, ex:ex + ew]
            
            # Enhance bright spots (glints)
            _, thresh = cv2.threshold(eye_roi, 200, 255, cv2.THRESH_BINARY)
            thresh = cv2.medianBlur(thresh, 5)
            
            # Find contours (potential glints)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Filter by size to identify potential glints
                if 2 < cv2.contourArea(contour) < 20:  # Adjust based on your setup
                    (cx, cy), radius = cv2.minEnclosingCircle(contour)
                    center = (int(cx + ex + x), int(cy + ey + y))  # Offset by face/eye ROI
                    
                    # Store glint details
                    glint_info = {
                        'area': cv2.contourArea(contour),
                        'center': center,
                        'radius': radius
                    }
                    print(glint_info)
                    results['glint_details'].append(glint_info)
                    
                    # Mark glint on processed image
                    cv2.circle(processed_img, center, int(radius), (0, 255, 0), 2)
                    results['glints_detected'] = True
        
        # Analyze Specular Reflections
        reflection_roi = gray[y:y + h, x:x + w]
        reflection_mask = cv2.inRange(reflection_roi, 180, 255)
        reflection_regions = cv2.bitwise_and(reflection_roi, reflection_roi, mask=reflection_mask)
        
        # Process reflection regions
        if reflection_regions.shape != processed_img[y:y + h, x:x + w].shape[:2]:
            reflection_regions = cv2.resize(reflection_regions, (w, h))
        
        if len(reflection_regions.shape) == 2:
            reflection_regions = cv2.cvtColor(reflection_regions, cv2.COLOR_GRAY2BGR)
        
        # Check for reflections
        if np.any(reflection_regions):
            results['reflection_detected'] = True
            results['reflection_details'].append({
                'region': (x, y, w, h),
                'intensity_range': (180, 255)
            })
            processed_img[y:y + h, x:x + w] = cv2.addWeighted(
                processed_img[y:y + h, x:x + w], 0.7, 
                reflection_regions, 0.3, 0
            )
    
    # Set face classification (replace with actual classification logic)
    results['face_classification'] = "Real"
    
    # Store processed image
    results['processed_image'] = processed_img
    
    # Print results (can be disabled if not needed)
    print(f"Faces found: {results['faces_found']}")
    if results['glints_detected']:
        print(f"Glints Detected: {len(results['glint_details'])} found")
    else:
        print("No glints detected")
    
    if results['reflection_detected']:
        print(f"Reflections Detected: {len(results['reflection_details'])} regions")
    else:
        print("No reflections detected")
    
    print(f"Face Classification: {results['face_classification']}")
    
    return results
img_path = "captured_face_Green.jpg"  # Path to your image file
img = cv2.imread(img_path)

# Ensure the image is loaded correctly
if img is not None:
    # Call the detect_glints_and_reflections function
    results = detect_glints_and_reflections(img)
else:
    print("Error: Could not load image.")

# Example usage:
# img = cv2.imread("your_image.jpg")
# results = detect_glints_and_reflections(img)

# # Display results if needed
# cv2.imshow('Detection Results', results['processed_image'])
# cv2.waitKey(0)
# cv2.destroyAllWindows()