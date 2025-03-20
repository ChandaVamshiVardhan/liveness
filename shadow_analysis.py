import cv2
import numpy as np
import mediapipe as mp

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
    elif 0.35 <= shadow_ratio < 0.77:
        # Gradual decrease from 1 to 0.1 as shadow ratio increases
        return 1 - (shadow_ratio - 0.35) * (0.9 / (0.77 - 0.35))
    elif shadow_ratio >= 0.77:
        # Gradual increase from 0.1 to 0 as shadow ratio increases
        return 0.1 - (shadow_ratio - 0.77) * (0.1 / (1.0 - 0.77))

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

    # Initialize MediaPipe Face Detection
    mp_face_detection = mp.solutions.face_detection
    face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.2)

    # Convert the image to RGB (required for MediaPipe)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Perform face detection
    results = face_detection.process(img_rgb)

    if not results.detections:
        print("No face detected in image.")
        return None

    # List to store shadow metrics for each face
    shadow_metrics = []
    overall_score = 0.0

    # Iterate through detected faces
    for detection in results.detections:
        # Get the bounding box of each face
        bboxC = detection.location_data.relative_bounding_box
        ih, iw, _ = img.shape
        x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)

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
    overall_score /= len(results.detections)

    return {
        'Shadow Ratio' : float(shadow_ratio * 100),
        'Score': overall_score,  # This is the final realness score (0 to 1)
        'Threshold' : '0.5'
    }
