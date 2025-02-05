# import cv2
# import time
# import numpy as np
# from lbp_module import detect_face, extract_lbp_features_from_cells, load_model
# from glint_reflection import detect_glints_and_reflections  # Import the glint detection function
# from shadow_analysis import shadow_analysis  # Import the shadow analysis function

# # Load pre-trained LBP model
# model = load_model("lbp_model.pkl")
# if model is None:
#     print("No model found. Please train the model first.")
#     exit()

# # Open webcam
# cap = cv2.VideoCapture(0)
# print("[INFO] Position your face inside the box. Press 'q' to quit.")

# # Define bounding box area
# FRAME_WIDTH, FRAME_HEIGHT = 640, 480
# BOX_X, BOX_Y, BOX_W, BOX_H = 200, 100, 240, 280  # Define position of face box

# def classify_face(image):
#     """Extract LBP features and predict Real/Fake."""
#     face_resized = cv2.resize(image, (200, 200))  # Resize for consistency
#     features = extract_lbp_features_from_cells(face_resized, "captured_face", grid_size=(7, 7), radius=3)

#     if features is None:
#         return None  # Skip if no features extracted

#     features = features.reshape(1, -1)
#     return "Real" if model.predict(features)[0] == 1 else "Fake"

# # Initialize results
# results = {}

# # Wait for face detection
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to capture video frame.")
#         break

#     faces, gray = detect_face(frame)

#     # Draw bounding box
#     cv2.rectangle(frame, (BOX_X, BOX_Y), (BOX_X + BOX_W, BOX_Y + BOX_H), (0, 255, 0), 2)

#     if len(faces) == 0:
#         cv2.putText(frame, "Face not detected. Please align your face.", (120, 50), 
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#         cv2.imshow("Face Detection", frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#         continue  # Wait until a face is detected

#     # Process only the first detected face
#     for (x, y, w, h) in faces:
#         if BOX_X < x < BOX_X + BOX_W and BOX_Y < y < BOX_Y + BOX_H:
#             face_roi = gray[y:y + h, x:x + w]
#             print("[INFO] Face detected. Checking identity...")

#             # Classify face using LBP
#             initial_result = classify_face(face_roi)
#             if initial_result is None:
#                 print("[INFO] Unable to classify face. Try again.")
#                 continue

#             print(f"[INFO] Initial Face Classification: {initial_result}")
#             break  # Stop checking other faces

#     if initial_result:
#         break  # Proceed if a face was classified

# # Blink different colors and capture images
# colors = {
#     "Red": (255, 0, 0),
#     "Green": (0, 255, 0),
#     "Blue": (0, 0, 255),
#     "Yellow": (0, 255, 255),
#     "White": (255, 255, 255)
# }

# captured_images = []

# for color_name, color_value in colors.items():
#     time.sleep(2)  # Pause before changing color
#     frame[:] = color_value  # Change background color
#     cv2.imshow("Face Detection", frame)
#     cv2.waitKey(500)  # Short delay to allow reflection

#     # Capture frame
#     ret, frame = cap.read()
#     if not ret:
#         print(f"[ERROR] Failed to capture image under {color_name} light.")
#         continue

#     faces, gray = detect_face(frame)
#     if len(faces) == 0:
#         print(f"[WARNING] No face detected under {color_name} light.")
#         continue

#     for (x, y, w, h) in faces:
#         if BOX_X < x < BOX_X + BOX_W and BOX_Y < y < BOX_Y + BOX_H:
#             face_roi = gray[y:y + h, x:x + w]
#             captured_images.append(frame)  # Add the full color frame, not grayscale
#             print(f"[INFO] Under {color_name} light: {initial_result}")

# # After capturing images, analyze shadow and glints/reflections
# for idx, img in enumerate(captured_images):
#     print(f"\nAnalyzing Image {idx+1} for shadows and glints/reflections...")

#     # Perform shadow analysis
#     print("Calling shadow_analysis function...")
#     shadow_analysis(img)  # This prints shadow analysis results
    
#     # Optionally, you can also check for glints and reflections using the glint_reflection function:
#     print("Calling detect_glints_and_reflections function...")
#     glints, reflections, glint_details = detect_glints_and_reflections(img)
#     print(f"Glints: {glints}, Reflections: {reflections}")
    
#     if glints:
#         for detail in glint_details:
#             print(f"Glint Detail: {detail}")

# # Final classification and decision
# print("\n--- Final Classification Results ---")
# for color_name, result in results.items():
#     print(f"{color_name} Light → {result}")

# if "Fake" in results.values():
#     final_decision = "Spoof Detected! ❌"
# else:
#     final_decision = "Genuine User ✅"

# print(f"\n[FINAL RESULT] {final_decision}")

# # Release resources
# cap.release()
# cv2.destroyAllWindows()

# import cv2
# import time
# import numpy as np
# from lbp_module import detect_face, extract_lbp_features_from_cells, load_model
# from glint_reflection import detect_glints_and_reflections  # Import the glint detection function
# from shadow_analysis import shadow_analysis  # Import the shadow analysis function

# # Load pre-trained LBP model
# model = load_model("lbp_model.pkl")
# if model is None:
#     print("No model found. Please train the model first.")
#     exit()

# # Open webcam
# cap = cv2.VideoCapture(0)
# print("[INFO] Position your face inside the box. Press 'q' to quit.")

# # Define bounding box area
# FRAME_WIDTH, FRAME_HEIGHT = 640, 480
# BOX_X, BOX_Y, BOX_W, BOX_H = 200, 100, 240, 280  # Define position of face box

# def classify_face(image):
#     """Extract LBP features and predict Real/Fake."""
#     face_resized = cv2.resize(image, (200, 200))  # Resize for consistency
#     features = extract_lbp_features_from_cells(face_resized, "captured_face", grid_size=(7, 7), radius=3)

#     if features is None:
#         return None  # Skip if no features extracted

#     features = features.reshape(1, -1)
#     return "Real" if model.predict(features)[0] == 1 else "Fake"

# # Initialize results
# results = {}

# # Wait for face detection
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to capture video frame.")
#         break

#     faces, gray = detect_face(frame)

#     # Draw bounding box
#     cv2.rectangle(frame, (BOX_X, BOX_Y), (BOX_X + BOX_W, BOX_Y + BOX_H), (0, 255, 0), 2)

#     if len(faces) == 0:
#         cv2.putText(frame, "Face not detected. Please align your face.", (120, 50), 
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#         cv2.imshow("Face Detection", frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#         continue  # Wait until a face is detected

#     # Process only the first detected face
#     for (x, y, w, h) in faces:
#         if BOX_X < x < BOX_X + BOX_W and BOX_Y < y < BOX_Y + BOX_H:
#             face_roi = gray[y:y + h, x:x + w]
#             print("[INFO] Face detected. Checking identity...")

#             # Classify face using LBP
#             initial_result = classify_face(face_roi)
#             if initial_result is None:
#                 print("[INFO] Unable to classify face. Try again.")
#                 continue

#             print(f"[INFO] Initial Face Classification: {initial_result}")
#             break  # Stop checking other faces

#     if initial_result:
#         break  # Proceed if a face was classified

# # Blink different colors and capture images
# colors = {
#     "Red": (255, 0, 0),
#     "Green": (0, 255, 0),
#     "Blue": (0, 0, 255),
#     "Yellow": (0, 255, 255),
#     "White": (255, 255, 255)
# }

# captured_images = []

# for color_name, color_value in colors.items():
#     time.sleep(2)  # Pause before changing color
#     frame[:] = color_value  # Change background color
#     cv2.imshow("Face Detection", frame)
#     cv2.waitKey(500)  # Short delay to allow reflection

#     # Capture frame
#     ret, frame = cap.read()
#     if not ret:
#         print(f"[ERROR] Failed to capture image under {color_name} light.")
#         continue

#     faces, gray = detect_face(frame)
#     if len(faces) == 0:
#         print(f"[WARNING] No face detected under {color_name} light.")
#         continue

#     for (x, y, w, h) in faces:
#         if BOX_X < x < BOX_X + BOX_W and BOX_Y < y < BOX_Y + BOX_H:
#             face_roi = gray[y:y + h, x:x + w]
#             captured_images.append(frame)  # Add the full color frame, not grayscale
#             print(f"[INFO] Under {color_name} light: {initial_result}")

# # After capturing images, analyze shadow and glints/reflections
# for idx, img in enumerate(captured_images):
#     print(f"\nAnalyzing Image {idx+1} for shadows and glints/reflections...")

#     # Perform shadow analysis
#     print("Calling shadow_analysis function...")
#     shadow_analysis(img)  # This prints shadow analysis results
    
#     # Optionally, you can also check for glints and reflections using the glint_reflection function:
#     print("Calling detect_glints_and_reflections function...")
#     glints, reflections, glint_details = detect_glints_and_reflections(img)
#     print(f"Glints: {glints}, Reflections: {reflections}")
    
#     if glints:
#         for detail in glint_details:
#             print(f"Glint Detail: {detail}")

# # Final classification and decision
# print("\n--- Final Classification Results ---")
# for color_name, result in results.items():
#     print(f"{color_name} Light → {result}")

# if "Fake" in results.values():
#     final_decision = "Spoof Detected! ❌"
# else:
#     final_decision = "Genuine User ✅"

# print(f"\n[FINAL RESULT] {final_decision}")

# # Release resources
# cap.release()
# cv2.destroyAllWindows()


import cv2
import time
import numpy as np
import os
from lbp_module import detect_face, extract_lbp_features_from_cells, load_model
from shadow_analysis import shadow_analysis  # Import the shadow analysis function
from glint_reflection import detect_glints_and_reflections  # Import the glint detection function

# Load pre-trained LBP model
model = load_model("lbp_model.pkl")
if model is None:
    print("No model found. Please train the model first.")
    exit()

# Open webcam
cap = cv2.VideoCapture(0)
print("[INFO] Position your face inside the box. Press 'q' to quit.")

# Define bounding box area
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
BOX_X, BOX_Y, BOX_W, BOX_H = 200, 100, 240, 280  # Define position of face box

# Color dictionary to blink
colors = {
    "Red": (255, 0, 0),
    "Green": (0, 255, 0),
    "Blue": (0, 0, 255),
    "Yellow": (0, 255, 255),
    "White": (255, 255, 255)
}

# Create a directory to save captured images if it doesn't exist
save_dir = "captured_images"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

def classify_face(image):
    """Extract LBP features and predict Real/Fake."""
    face_resized = cv2.resize(image, (200, 200))  # Resize for consistency
    features = extract_lbp_features_from_cells(face_resized, "captured_face", grid_size=(7, 7), radius=3)

    if features is None:
        return None  # Skip if no features extracted

    features = features.reshape(1, -1)
    return "Real" if model.predict(features)[0] == 1 else "Fake"

# Initialize results
results = {}

# Wait for face detection
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture video frame.")
        break

    faces, gray = detect_face(frame)

    # Draw bounding box
    cv2.rectangle(frame, (BOX_X, BOX_Y), (BOX_X + BOX_W, BOX_Y + BOX_H), (0, 255, 0), 2)

    if len(faces) == 0:
        cv2.putText(frame, "Face not detected. Please align your face.", (120, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue  # Wait until a face is detected

    # Process only the first detected face
    for (x, y, w, h) in faces:
        if BOX_X < x < BOX_X + BOX_W and BOX_Y < y < BOX_Y + BOX_H:
            face_roi = gray[y:y + h, x:x + w]
            print("[INFO] Face detected. Checking identity...")

            # Classify face using LBP
            initial_result = classify_face(face_roi)
            if initial_result is None:
                print("[INFO] Unable to classify face. Try again.")
                continue

            print(f"[INFO] Initial Face Classification: {initial_result}")
            break  # Stop checking other faces

    if initial_result:
        break  # Proceed if a face was classified

# Blink different colors and capture images
captured_images = []

for color_name, color_value in colors.items():
    time.sleep(2)  # Pause before changing color
    frame[:] = color_value  # Change background color
    cv2.imshow("Face Detection", frame)
    cv2.waitKey(500)  # Short delay to allow reflection

    # Capture the frame when the color is blinking
    ret, frame = cap.read()
    if not ret:
        print(f"[ERROR] Failed to capture image under {color_name} light.")
        continue

    faces, gray = detect_face(frame)
    if len(faces) == 0:
        print(f"[WARNING] No face detected under {color_name} light.")
        continue

    # Save the captured image to disk
    image_filename = f"{save_dir}/{color_name}_capture_{int(time.time())}.jpg"
    cv2.imwrite(image_filename, frame)
    captured_images.append(frame)

    print(f"[INFO] Captured and saved image under {color_name} light")

# After capturing images, analyze shadow and glints/reflections
for idx, img in enumerate(captured_images):
    print(f"\nAnalyzing Image {idx+1} for shadows and glints/reflections...")

    # Perform shadow analysis
    print("Calling shadow_analysis function...")
    shadow_analysis(img)  # This prints shadow analysis results
    
    # Optionally, you can also check for glints and reflections using the glint_reflection function:
    print("Calling detect_glints_and_reflections function...")
    glints, reflections, glint_details = detect_glints_and_reflections(img)
    print(f"Glints: {glints}, Reflections: {reflections}")
    
    if glints:
        for detail in glint_details:
            print(f"Glint Detail: {detail}")

    # Also classify the face using LBP for Real/Fake prediction
    faces, gray = detect_face(img)  # Detect faces again in the captured image
    if len(faces) > 0:
        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]
            lbp_result = classify_face(face_roi)
            print(f"LBP Classification Result: {lbp_result}")
            results[color_name] = lbp_result

# Final classification and decision
print("\n--- Final Classification Results ---")
for color_name, result in results.items():
    print(f"{color_name} Light → {result}")

if "Fake" in results.values():
    final_decision = "Spoof Detected! ❌"
else:
    final_decision = "Genuine User ✅"

print(f"\n[FINAL RESULT] {final_decision}")

# Release resources
cap.release()
cv2.destroyAllWindows()
