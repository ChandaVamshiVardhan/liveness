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

def calculate_realness_score(shadow_ratio):
    """
    Calculate the realness score based on the shadow ratio.
    
    Args:
        shadow_ratio (float): The calculated shadow ratio (0 to 1).
    
    Returns:
        float: A score between 0 and 1 representing realness.
    """
    # Gradual realness score calculation based on shadow ratio
    if shadow_ratio < 0.06:
        return 1.0  # Real (shadow too little)
    elif 0.06 <= shadow_ratio < 0.35:
        # Gradual decrease from 1 to 0.5 as shadow ratio increases
        return 1 - (shadow_ratio - 0.06) * (0.5 / (0.35 - 0.06))
    elif 0.35 <= shadow_ratio < 0.80:
        # Gradual decrease from 1 to 0.1 as shadow ratio increases
        return 1 - (shadow_ratio - 0.35) * (0.9 / (0.80 - 0.35))
    elif shadow_ratio >= 0.80:
        # Gradual increase from 0.1 to 0 as shadow ratio increases
        return 0.1 - (shadow_ratio - 0.80) * (0.1 / (1.0 - 0.80))

    return 0  # Default to 0 for cases that are outside the expected range

def shadow_analysis(img):
    """
    Perform shadow analysis on the entire image and calculate realness score.
    
    Args:
        img: numpy.ndarray - Input image
    
    Returns:
        dict: Contains realness score and number of faces detected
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

    # List to store shadow metrics for each face
    shadow_metrics = []
    overall_score = 0.0

    for (x, y, w, h) in faces:
        # Extract the face ROI (Region of Interest)
        face_roi = gray[y:y+h, x:x+w]

        # Threshold to extract shadow regions
        _, thresh = cv2.threshold(face_roi, 60, 255, cv2.THRESH_BINARY_INV)

        # Calculate shadow ratio
        shadow_ratio = float(np.sum(thresh == 255) / (w * h))

        # Calculate realness score from the shadow ratio
        realness_score = calculate_realness_score(shadow_ratio)

        # Append the metrics for each face
        shadow_metrics.append({
            'face_region': {'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h)},
            'shadow_ratio': float(shadow_ratio * 100),  # shadow ratio as percentage
            'realness_score': realness_score
        })

        # Aggregate the realness scores (average for all detected faces)
        overall_score += realness_score

    # Calculate the overall realness score (average realness score of all faces)
    overall_score /= len(faces)

    return {
        'Shadow Ratio' : float(shadow_ratio * 100),
        'Score': overall_score,  # This is the final realness score (0 to 1)
        'Threshold' : '0'
        # 'Thresholds': {
        #     '0-6%': 'Real (score 1)',
        #     '6-35%': 'Gradual (score decreases)',
        #     '35-80%': 'Real (score gradually decreases)',
        #     '80%+': 'Fake (score gradually decreases)'
        # }
    }

