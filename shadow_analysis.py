# import cv2
# import numpy as np

# def shadow_analysis(image_path):
#     # Load the image
#     img = cv2.imread(image_path)
#     if img is None:
#         print("Error: Image not found!")
#         return

#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Detect face
#     face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

#     for (x, y, w, h) in faces:
#         # Extract the face ROI
#         face_roi = gray[y:y+h, x:x+w]

#         # Enhance shadows using edge detection
#         edges = cv2.Canny(face_roi, 50, 150)

#         # Threshold to extract shadow regions
#         _, thresh = cv2.threshold(face_roi, 60, 255, cv2.THRESH_BINARY_INV)

#         # Combine edges and threshold for shadow visibility
#         combined = cv2.bitwise_or(edges, thresh)

#         # Display the results
#         cv2.imshow("Original Face ROI", face_roi)
#         cv2.imshow("Shadow Detection (Edges)", edges)
#         cv2.imshow("Thresholded Shadows", thresh)
#         cv2.imshow("Combined Shadow Analysis", combined)

#         # Analyze shadow distribution (e.g., percentage of dark areas)
#         shadow_ratio = np.sum(thresh == 255) / (w * h)  # Shadow ratio calculation
#         print(f"Shadow ratio in the face region: {shadow_ratio * 100:.2f}%")

#     # Wait for a key press to close the windows
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()

# # Provide the path to your image here
# image_path = 'captured_fake.jpg'

# # Call the function with the image path
# shadow_analysis(image_path)


import cv2
import numpy as np
def shadow_analysis(img):
    """
    Perform shadow analysis on the entire image and calculate shadow metrics.
    
    Args:
        img: numpy.ndarray - Input image
    
    Returns:
        dict: Contains shadow_ratio and number of faces detected
    """
    if img is None:
        print("Error: Invalid image!")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Load face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) == 0:
        print("No face detected in image.")
        return None

    shadow_metrics = []
    for (x, y, w, h) in faces:
        # Extract the face ROI
        face_roi = gray[y:y+h, x:x+w]

        # Threshold to extract shadow regions
        _, thresh = cv2.threshold(face_roi, 60, 255, cv2.THRESH_BINARY_INV)

        # Calculate shadow ratio
        shadow_ratio = float(np.sum(thresh == 255) / (w * h))
        
        shadow_metrics.append({
            'face_region': {'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h)},
            'shadow_ratio': float(shadow_ratio * 100)
        })

    return {
        'shadow_metrics': shadow_metrics,
        'faces_detected': len(faces)
    }
