import cv2
import numpy as np
from scipy.stats import entropy

def analyze_texture_patterns(roi):
    """Analyze texture patterns using LBP-like features."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    
    # Calculate gradient magnitude
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    
    # Calculate texture uniformity
    texture_entropy = entropy(gradient_magnitude.flatten())
    
    # Analyze texture patterns
    texture_score = np.mean(gradient_magnitude)
    return texture_score, texture_entropy

def analyze_color_consistency(roi):
    """Analyze color consistency and distribution."""
    # Convert to different color spaces for analysis
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    
    # Analyze color distributions
    color_variance = np.var(hsv[:,:,1])  # Saturation variance
    color_range = np.ptp(ycrcb[:,:,0])   # Luminance range
    
    return color_variance, color_range

def detect_moire_patterns(roi):
    """Detect moiré patterns often present in printed photos."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    
    # Apply FFT to detect regular patterns
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift)
    
    # Analyze frequency distribution
    frequency_score = np.sum(magnitude_spectrum > np.mean(magnitude_spectrum))
    return frequency_score

def analyze_depth_variation(face_roi):
    """Analyze depth variation using gradient analysis."""
    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
    
    # Calculate gradients in both directions
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Calculate gradient magnitude and direction
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    direction = np.arctan2(sobely, sobelx)
    
    # Analyze depth variation
    depth_score = np.std(magnitude)
    return depth_score

def detect_glints_and_reflections(img):
    """
    Enhanced detection of real vs fake faces using multiple analysis techniques.
    
    Args:
        img: numpy.ndarray - Input image in BGR format
        
    Returns:
        dict: Dictionary containing detection results and analysis scores
    """
    # Initialize results dictionary
    results = {
        'glints_detected': False,
        'reflection_detected': False,
        'face_classification': None,
        'glint_details': [],
        'reflection_details': [],
        'processed_image': None,
        'faces_found': 0,
        'analysis_scores': {},
        'confidence_score': 0.0
    }
    
    # Create a copy of the image for processing
    processed_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Load cascade classifiers
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    results['faces_found'] = len(faces)
    
    if len(faces) == 0:
        results['face_classification'] = "Unknown (No face detected)"
        results['confidence_score'] = 0.0
        return results
    
    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w]
        
        # 1. Texture Analysis
        texture_score, texture_entropy = analyze_texture_patterns(face_roi)
        results['analysis_scores']['texture_score'] = texture_score
        results['analysis_scores']['texture_entropy'] = texture_entropy
        
        # 2. Color Analysis
        color_variance, color_range = analyze_color_consistency(face_roi)
        results['analysis_scores']['color_variance'] = color_variance
        results['analysis_scores']['color_range'] = color_range
        
        # 3. Moiré Pattern Detection
        moire_score = detect_moire_patterns(face_roi)
        results['analysis_scores']['moire_score'] = moire_score
        
        # 4. Depth Analysis
        depth_score = analyze_depth_variation(face_roi)
        results['analysis_scores']['depth_score'] = depth_score
        
        # Process eyes for glints (enhanced from previous version)
        face_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(face_gray)
        
        for (ex, ey, ew, eh) in eyes:
            eye_roi = face_gray[ey:ey+eh, ex:ex+ew]
            
            # Enhanced glint detection
            _, thresh = cv2.threshold(eye_roi, 200, 255, cv2.THRESH_BINARY)
            thresh = cv2.medianBlur(thresh, 5)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                if 2 < cv2.contourArea(contour) < 20:
                    (cx, cy), radius = cv2.minEnclosingCircle(contour)
                    center = (int(cx + ex + x), int(cy + ey + y))
                    
                    results['glint_details'].append({
                        'area': cv2.contourArea(contour),
                        'center': center,
                        'radius': radius
                    })
                    cv2.circle(processed_img, center, int(radius), (0, 255, 0), 2)
                    results['glints_detected'] = True
        
        # Analyze reflections (enhanced from previous version)
        reflection_mask = cv2.inRange(face_gray, 180, 255)
        reflection_regions = cv2.bitwise_and(face_gray, face_gray, mask=reflection_mask)
        
        if np.any(reflection_regions):
            results['reflection_detected'] = True
            results['reflection_details'].append({
                'region': (x, y, w, h),
                'intensity_range': (180, 255)
            })
    
    # Calculate final confidence score and classification
    confidence_score = 0.0
    fake_indicators = 0
    
    # Weight and combine various factors
    if results['analysis_scores']['texture_entropy'] < 3.0:  # Low texture variation
        fake_indicators += 1
    if results['analysis_scores']['moire_score'] > 1000:  # High frequency patterns
        fake_indicators += 2
    if results['analysis_scores']['depth_score'] < 10:  # Low depth variation
        fake_indicators += 1
    if not results['glints_detected']:  # No natural eye reflections
        fake_indicators += 1
    
    # Calculate confidence score (0-1 range)
    confidence_score = max(0, min(1, 1 - (fake_indicators / 5)))
    results['confidence_score'] = confidence_score
    
    # Classify based on confidence score
    if confidence_score > 0.7:
        results['face_classification'] = "Real"
    elif confidence_score < 0.3:
        results['face_classification'] = "Fake"
    else:
        results['face_classification'] = "Uncertain"
    
    # Store processed image
    results['processed_image'] = processed_img
    
    # Print detailed analysis (can be disabled if not needed)
    print("\nDetailed Analysis Results:")
    print(f"Face Classification: {results['face_classification']}")
    print(f"Confidence Score: {confidence_score:.2f}")
    print("\nAnalysis Scores:")
    for key, value in results['analysis_scores'].items():
        print(f"{key}: {value:.2f}")
    
    return results

# Example usage:
# img = cv2.imread("test_image.jpg")
# results = detect_glints_and_reflections(img)
# 
# if results['processed_image'] is not None:
#     cv2.imshow('Analysis Results', results['processed_image'])
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()