# import cv2
# from lbp_module import detect_face, extract_lbp_features_from_cells, load_model

# def capture_and_classify():
#     # Load the pre-trained model
#     model = load_model("lbp_model.pkl")
#     if model is None:
#         print("No model found. Please train the model first.")
#         return

#     # Open webcam
#     cap = cv2.VideoCapture(0)
#     print("[INFO] Press 'q' to quit.")

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             print("Failed to capture video frame.")
#             break

#         faces, gray = detect_face(frame)

#         if len(faces) > 1:
#             print("Only one person should be in front of the camera. Skipping frame.")
#             continue

#         if len(faces) == 1:
#             (x, y, w, h) = faces[0]
#             face_roi = gray[y:y + h, x:x + w]
#             face_resized = cv2.resize(face_roi, (200, 200))

#             # Extract LBP features
#             features = extract_lbp_features_from_cells(face_resized).reshape(1, -1)

#             # Predict using the model
#             prediction = model.predict(features)[0]
#             label = "Real" if prediction == 1 else "Fake"

#             # Display the prediction on the frame
#             cv2.putText(frame, f"Prediction: {label}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
#             cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

#         # Show the video feed
#         cv2.imshow("Spoof Detection", frame)

#         # Break on 'q' key press
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break

#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     capture_and_classify()
import cv2
import time
from lbp_module import detect_face, extract_lbp_features_from_cells, load_model

def detect_spoof():
    """
    Detect spoof (fake) images or real faces using the pre-trained LBP model.
    This function captures live video frames from the webcam, processes them, and classifies faces
    as 'Real' or 'Fake' (spoofed).
    """
    # Load the pre-trained LBP model
    model = load_model("lbp_model.pkl")
    if model is None:
        print("No model found. Please train the model first.")
        return

    # Open webcam
    cap = cv2.VideoCapture(0)
    print("[INFO] Press 'q' to quit.")

    skipped_counter = {"skipped": 0}  # Initialize skipped counter

    # Flag to indicate whether face is detected and processed
    face_detected = False

    while True:
        # Capture each frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture video frame.")
            break

        # Detect faces in the current frame
        faces, gray = detect_face(frame)

        # If no faces are detected, skip the frame and continue waiting
        if len(faces) == 0:
            if not face_detected:  # Only print once when no face is detected
                print("[INFO] No faces detected. Waiting for a face...")
            continue

        # If a face is detected, process it
        if not face_detected:
            print("[INFO] Face detected. Processing...")

        # Process the first face detected (modify if you want to process multiple faces)
        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face_roi, (200, 200))  # Resize for consistency

            # Extract LBP features using the correct parameters
            features = extract_lbp_features_from_cells(
                face_resized,  # Grayscale face image
                image_name="captured_frame",  # Give a placeholder name for this frame
                grid_size=(7, 7),  # Divide the face into 7x7 grid
                radius=3,  # LBP radius (can be adjusted)
                skipped_counter=skipped_counter  # Track skipped frames if necessary
            )

            # Check if features are extracted successfully
            if features is None:
                print("[INFO] No features extracted. Skipping this frame.")
                continue

            # Reshape features for prediction
            features = features.reshape(1, -1)

            # Use the trained model to predict if the face is 'Real' or 'Fake'
            prediction = model.predict(features)[0]
            label = "Real" if prediction == 1 else "Fake"

            # Draw the bounding box around the detected face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Prediction: {label}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Mark that the face has been detected and processed
            face_detected = True

        # Show the current video frame with bounding box and label
        cv2.imshow("Spoof Detection", frame)

        # Exit on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Reset the face detection flag after processing
        if face_detected:
            face_detected = False  # Wait for the next face

    # Release the webcam and close all OpenCV windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_spoof()
