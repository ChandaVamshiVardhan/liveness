# import cv2
# import numpy as np
# from skimage.feature import local_binary_pattern
# import joblib
# import os

# # Function to detect faces from an image
# def detect_face(image):
#     """
#     Detect faces in an image and return the face ROI and grayscale image.
#     """
#     if len(image.shape) == 2:  # Grayscale image (1 channel)
#         gray = image
#     else:  # Color image (3 channels)
#         gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
#     face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
#     return faces, gray

# # Function to divide an ROI into 7x7 cells and compute LBP features
# def extract_lbp_features_from_cells(image, image_name, grid_size=(7, 7), radius=3, skipped_counter=None, skipped_dir=None, label=None):
#     """
#     Extract LBP features from a face ROI divided into a grid of cells.
#     If no face is detected, save the image to the skipped directory.
#     """
#     faces, gray = detect_face(image)

#     # If no face is detected, handle skipped image
#     if len(faces) == 0:
#         print(f"[WARNING] No face detected in image: {image_name}.")
#         if skipped_counter is not None:
#             skipped_counter["skipped"] += 1  # Increment skipped count

#         if skipped_dir is not None and label is not None:
#             skipped_path = os.path.join(skipped_dir, f"{label}_skipped")
#             os.makedirs(skipped_path, exist_ok=True)
#             cv2.imwrite(os.path.join(skipped_path, image_name), image)
        
#         return None

#     # Process the first detected face
#     for (x, y, w, h) in faces:
#         face_roi = gray[y:y+h, x:x+w]
#         break

#     height, width = face_roi.shape
#     cell_height = height // grid_size[0]
#     cell_width = width // grid_size[1]

#     lbp_histograms = []

#     for i in range(grid_size[0]):
#         for j in range(grid_size[1]):
#             y_start = i * cell_height
#             y_end = y_start + cell_height
#             x_start = j * cell_width
#             x_end = x_start + cell_width

#             cell = face_roi[y_start:y_end, x_start:x_end]

#             n_points = 8 * radius
#             METHOD = 'uniform'
#             lbp = local_binary_pattern(cell, n_points, radius, METHOD)

#             histogram, _ = np.histogram(
#                 lbp.ravel(),
#                 bins=np.arange(0, n_points + 3),
#                 range=(0, n_points + 2)
#             )
#             histogram = histogram / np.sum(histogram)
#             lbp_histograms.append(histogram)

#     return np.concatenate(lbp_histograms)

# # Function to save a model
# def save_model(model, filename="lbp_model.pkl"):
#     joblib.dump(model, filename)
#     print(f"Model saved to {filename}")

# # Function to load a model
# def load_model(filename="lbp_model.pkl"):
#     if os.path.exists(filename):
#         model = joblib.load(filename)
#         print(f"Model loaded from {filename}")
#         return model
#     else:
#         print("No model found.")
#         return None

# # Example of how to use this with data processing
# def prepare_data(base_path, skipped_dir, log_interval=100):
#     """
#     Prepare data by extracting LBP features from the images in the dataset.
#     """
#     X = []
#     y = []
#     image_count = 0
#     skipped_counter = {"skipped": 0}

#     for label in ["real", "fake"]:
#         label_path = os.path.join(base_path, label)
#         if not os.path.isdir(label_path):
#             continue

#         print(f"[INFO] Processing label: {label}")
#         for img_name in os.listdir(label_path):
#             img_path = os.path.join(label_path, img_name)
#             image_count += 1

#             if image_count % log_interval == 0:
#                 print(f"[DEBUG] Processed {image_count} images so far...")

#             image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#             if image is None:
#                 print(f"[WARNING] Unable to read image {img_name}. Skipping.")
#                 continue

#             face_resized = cv2.resize(image, (200, 200))

#             features = extract_lbp_features_from_cells(
#                 face_resized, 
#                 image_name=img_name, 
#                 skipped_counter=skipped_counter, 
#                 skipped_dir=skipped_dir, 
#                 label=label
#             )

#             if features is not None:
#                 X.append(features)
#                 y.append(1 if label == "real" else 0)

#     print(f"[INFO] Data preparation complete: {len(X)} samples processed.")
#     print(f"[INFO] Skipped {skipped_counter['skipped']} images due to no face detection.")
#     return np.array(X), np.array(y)
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import joblib
import os

# Function to detect faces from an image
def detect_face(image):
    """
    Detect faces in an image and return the face ROI and grayscale image.
    """
    # Check if the image is already grayscale (1 channel)
    if len(image.shape) == 2:  # Grayscale image (1 channel)
        gray = image
    else:  # Color image (3 channels)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return faces, gray


# Function to divide an ROI into 7x7 cells and compute LBP features
def extract_lbp_features_from_cells(image, image_name, grid_size=(7, 7), radius=3, skipped_counter=None):
    """
    Extract LBP features from a face ROI divided into a grid of cells.
    
    Parameters:
    - image: The image in which the face is detected (grayscale).
    - image_name: The name of the image to be printed if no face is detected.
    - grid_size: Tuple specifying the grid dimensions (default is 7x7).
    - radius: The radius for LBP computation (default is 3).
    - skipped_counter: A dictionary to keep track of skipped images if needed.
    
    Returns:
    - A concatenated histogram of LBP features from all cells, or None if no face is detected.
    """
    # Detect faces in the image using the detect_face function
    faces, gray = detect_face(image)

    # If no face is detected, skip the image, print the image name, and update skipped counter
    if len(faces) == 0:
        print(f"[WARNING] No face detected in image: {image_name}.")
        if skipped_counter is not None:
            skipped_counter["skipped"] += 1  # Increment skipped count
        return None

    # Process the first detected face (you can modify this if there are multiple faces)
    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        break

    # Get the dimensions of the face ROI
    height, width = face_roi.shape
    cell_height = height // grid_size[0]
    cell_width = width // grid_size[1]

    lbp_histograms = []

    # Iterate over each cell in the grid
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            # Define the cell boundaries
            y_start = i * cell_height
            y_end = y_start + cell_height
            x_start = j * cell_width
            x_end = x_start + cell_width

            # Extract the cell
            cell = face_roi[y_start:y_end, x_start:x_end]

            # Compute LBP for the cell
            n_points = 8 * radius
            METHOD = 'uniform'
            lbp = local_binary_pattern(cell, n_points, radius, METHOD)

            # Compute histogram of LBP values for the cell
            histogram, _ = np.histogram(
                lbp.ravel(),
                bins=np.arange(0, n_points + 3),
                range=(0, n_points + 2)
            )
            # Normalize the histogram and append to the list
            histogram = histogram / np.sum(histogram)
            lbp_histograms.append(histogram)

    # Concatenate all histograms into a single feature vector
    return np.concatenate(lbp_histograms)

# Function to save a model
def save_model(model, filename="lbp_model.pkl"):
    """
    Save the trained model to a file using joblib.
    """
    joblib.dump(model, filename)
    print(f"Model saved to {filename}")

# Function to load a model
def load_model(filename="lbp_model.pkl"):
    """
    Load a model from a file using joblib.
    """
    if os.path.exists(filename):
        model = joblib.load(filename)
        print(f"Model loaded from {filename}")
        return model
    else:
        print("No model found.")
        return None


# Example of how to use this with data processing

def prepare_data(base_path, log_interval=100):
    """
    Prepare data by extracting LBP features from the images in the dataset.
    """
    X = []
    y = []
    image_count = 0  # Counter for logging progress
    skipped_counter = {"skipped": 0}  # Dictionary to track skipped images

    for label in ["real", "fake"]:
        label_path = os.path.join(base_path, label)
        if not os.path.isdir(label_path):
            continue

        print(f"[INFO] Processing label: {label}")
        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)
            image_count += 1

            # Print progress after every 'log_interval' images
            if image_count % log_interval == 0:
                print(f"[DEBUG] Processed {image_count} images so far...")

            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"[WARNING] Unable to read image {img_name}. Skipping.")
                continue

            # Resize image to standard size
            face_resized = cv2.resize(image, (200, 200))

            # Extract LBP features using the updated method
            features = extract_lbp_features_from_cells(face_resized, img_name, skipped_counter=skipped_counter)

            # Debugging: Print LBP histogram for every 'log_interval' images
            if image_count % log_interval == 0:
                print(f"[DEBUG] Extracted LBP histogram for image {img_name}: {features}")

            if features is not None:
                X.append(features)
                y.append(1 if label == "real" else 0)

    print(f"[INFO] Data preparation complete: {len(X)} samples processed.")
    print(f"[INFO] Skipped {skipped_counter['skipped']} images due to no face detection.")
    return np.array(X), np.array(y)