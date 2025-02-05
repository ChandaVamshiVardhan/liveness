# import os
# import cv2
# import numpy as np
# from sklearn.svm import SVC
# from sklearn.metrics import classification_report, accuracy_score
# from lbp_module import extract_lbp_features_from_cells, save_model


# def prepare_data(base_path, log_interval=100):
#     """
#     Prepare data by extracting LBP features from the images in the dataset.
#     """
#     X = []
#     y = []
#     image_count = 0  # Counter for logging progress

#     for label in ["real", "fake"]:
#         label_path = os.path.join(base_path, label)
#         if not os.path.isdir(label_path):
#             continue

#         print(f"[INFO] Processing label: {label}")
#         for img_name in os.listdir(label_path):
#             img_path = os.path.join(label_path, img_name)
#             image_count += 1

#             # Print progress after every 'log_interval' images
#             if image_count % log_interval == 0:
#                 print(f"[DEBUG] Processed {image_count} images so far...")

#             image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#             if image is None:
#                 print(f"[WARNING] Unable to read image {img_name}. Skipping.")
#                 continue

#             # Resize image to standard size
#             face_resized = cv2.resize(image, (200, 200))

#             # Extract LBP features using the updated method
#             features = extract_lbp_features_from_cells(face_resized)

#             # Debugging: Print LBP histogram for every 'log_interval' images
#             if image_count % log_interval == 0:
#                 print(f"[DEBUG] Extracted LBP histogram for image {img_name}: {features}")

#             X.append(features)
#             y.append(1 if label == "real" else 0)

#     print(f"[INFO] Data preparation complete: {len(X)} samples processed.")
#     return np.array(X), np.array(y)


# def evaluate_model(model, X_test, y_test, log_interval=100):
#     """
#     Evaluate the model and print predictions and accuracy at intervals.
#     """
#     predictions = []
#     intermediate_accuracies = []
#     for i in range(len(X_test)):
#         prediction = model.predict([X_test[i]])[0]
#         predictions.append(prediction)

#         # Calculate accuracy at intervals
#         if (i + 1) % log_interval == 0 or (i + 1) == len(X_test):
#             current_accuracy = accuracy_score(y_test[:i + 1], predictions)
#             intermediate_accuracies.append((i + 1, current_accuracy))
#             print(f"[DEBUG] Processed {i + 1}/{len(X_test)} test samples. "
#                   f"Intermediate Accuracy: {current_accuracy * 100:.2f}%")

#     final_accuracy = accuracy_score(y_test, predictions)
#     return predictions, final_accuracy, intermediate_accuracies


# if __name__ == "__main__":
#     # Paths
#     training_path = "images/training"
#     validation_path = "images/validation"  # Path to validation images
#     testing_path = "images/testing"

#     # Prepare training data
#     print("[INFO] Preparing training data...")
#     X_train, y_train = prepare_data(training_path, log_interval=100)
#     print(f"[DEBUG] Training data shape: {X_train.shape}, Labels: {y_train.shape}")

#     # Prepare validation data
#     print("[INFO] Preparing validation data...")
#     X_val, y_val = prepare_data(validation_path, log_interval=100)
#     print(f"[DEBUG] Validation data shape: {X_val.shape}, Labels: {y_val.shape}")

#     # Prepare testing data
#     print("[INFO] Preparing testing data...")
#     X_test, y_test = prepare_data(testing_path, log_interval=100)
#     print(f"[DEBUG] Testing data shape: {X_test.shape}, Labels: {y_test.shape}")

#     # Train SVM model
#     print("[INFO] Training the model...")
#     model = SVC(kernel="linear", probability=True, random_state=42)
#     model.fit(X_train, y_train)
#     print("[DEBUG] Model training completed.")

#     # Use validation set to monitor overfitting and tune hyperparameters
#     print("[INFO] Evaluating on the validation set...")
#     predictions_val = model.predict(X_val)
#     val_accuracy = accuracy_score(y_val, predictions_val)
#     print(f"[INFO] Validation Accuracy: {val_accuracy * 100:.2f}%")

#     # Evaluate the model on the test set
#     print("[INFO] Evaluating the model on the test set...")
#     predictions_test = model.predict(X_test)
#     test_accuracy = accuracy_score(y_test, predictions_test)
#     print(f"[INFO] Test Accuracy: {test_accuracy * 100:.2f}%")

#     # Print classification report for the test set
#     print("[INFO] Classification Report on Test Set:")
#     print(classification_report(y_test, predictions_test))

#     # Save the model
#     save_model(model, "lbp_model.pkl")
# import os
# import cv2
# import numpy as np
# from sklearn.svm import SVC
# from sklearn.metrics import classification_report, accuracy_score
# from lbp_module import prepare_data, save_model, extract_lbp_features_from_cells

# def evaluate_model(model, X_test, y_test, log_interval=100):
#     """
#     Evaluate the model and print predictions and accuracy at intervals.
#     """
#     predictions = []
#     intermediate_accuracies = []
#     for i in range(len(X_test)):
#         prediction = model.predict([X_test[i]])[0]
#         predictions.append(prediction)

#         # Calculate accuracy at intervals
#         if (i + 1) % log_interval == 0 or (i + 1) == len(X_test):
#             current_accuracy = accuracy_score(y_test[:i + 1], predictions)
#             intermediate_accuracies.append((i + 1, current_accuracy))
#             print(f"[DEBUG] Processed {i + 1}/{len(X_test)} test samples. "
#                   f"Intermediate Accuracy: {current_accuracy * 100:.2f}%")

#     final_accuracy = accuracy_score(y_test, predictions)
#     return predictions, final_accuracy, intermediate_accuracies


# if __name__ == "__main__":
#     # Paths
#     training_path = "images/training"
#     validation_path = "images/validation"
#     testing_path = "images/testing"
#     skipped_dir = "images_skipped"  # Directory for skipped images

#     # Prepare training data
#     print("[INFO] Preparing training data...")
#     X_train, y_train = prepare_data(training_path, skipped_dir, log_interval=100)
#     print(f"[DEBUG] Training data shape: {X_train.shape}, Labels: {y_train.shape}")

#     # Prepare validation data
#     print("[INFO] Preparing validation data...")
#     X_val, y_val = prepare_data(validation_path, skipped_dir, log_interval=100)
#     print(f"[DEBUG] Validation data shape: {X_val.shape}, Labels: {y_val.shape}")

#     # Prepare testing data
#     print("[INFO] Preparing testing data...")
#     X_test, y_test = prepare_data(testing_path, skipped_dir, log_interval=100)
#     print(f"[DEBUG] Testing data shape: {X_test.shape}, Labels: {y_test.shape}")

#     # Train SVM model
#     print("[INFO] Training the model...")
#     model = SVC(kernel="linear", probability=True, random_state=42)
#     model.fit(X_train, y_train)
#     print("[DEBUG] Model training completed.")

#     # Evaluate the model on the validation set
#     print("[INFO] Evaluating on the validation set...")
#     predictions_val = model.predict(X_val)
#     val_accuracy = accuracy_score(y_val, predictions_val)
#     print(f"[INFO] Validation Accuracy: {val_accuracy * 100:.2f}%")

#     # Evaluate the model on the test set
#     print("[INFO] Evaluating the model on the test set...")
#     predictions_test = model.predict(X_test)
#     test_accuracy = accuracy_score(y_test, predictions_test)
#     print(f"[INFO] Test Accuracy: {test_accuracy * 100:.2f}%")

#     # Print classification report for the test set
#     print("[INFO] Classification Report on Test Set:")
#     print(classification_report(y_test, predictions_test))

#     # Save the model
#     save_model(model, "lbp_model.pkl")



    # train_and_test.py
import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from lbp_module import extract_lbp_features_from_cells, save_model, load_model

# Function to prepare data by extracting LBP features from images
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

            # Extract LBP features
            features = extract_lbp_features_from_cells(face_resized, img_name, skipped_counter=skipped_counter)

            if features is not None:
                X.append(features)
                y.append(1 if label == "real" else 0)

    print(f"[INFO] Data preparation complete: {len(X)} samples processed.")
    print(f"[INFO] Skipped {skipped_counter['skipped']} images due to no face detection.")
    return np.array(X), np.array(y)


# Function to evaluate the model and print predictions and accuracy at intervals
def evaluate_model(model, X_test, y_test, log_interval=100):
    """
    Evaluate the model and print predictions and accuracy at intervals.
    """
    predictions = []
    intermediate_accuracies = []
    for i in range(len(X_test)):
        prediction = model.predict([X_test[i]])[0]
        predictions.append(prediction)

        # Calculate accuracy at intervals
        if (i + 1) % log_interval == 0 or (i + 1) == len(X_test):
            current_accuracy = accuracy_score(y_test[:i + 1], predictions)
            intermediate_accuracies.append((i + 1, current_accuracy))
            print(f"[DEBUG] Processed {i + 1}/{len(X_test)} test samples. "
                  f"Intermediate Accuracy: {current_accuracy * 100:.2f}%")

    final_accuracy = accuracy_score(y_test, predictions)
    return predictions, final_accuracy, intermediate_accuracies



if __name__ == "__main__":
    # Paths
    training_path = "images/training"
    validation_path = "images/validation"  # Path to validation images
    testing_path = "images/testing"

    # Prepare training data
    print("[INFO] Preparing training data...")
    X_train, y_train = prepare_data(training_path, log_interval=100)
    print(f"[DEBUG] Training data shape: {X_train.shape}, Labels: {y_train.shape}")

    # Prepare validation data
    print("[INFO] Preparing validation data...")
    X_val, y_val = prepare_data(validation_path, log_interval=100)
    print(f"[DEBUG] Validation data shape: {X_val.shape}, Labels: {y_val.shape}")

    # Prepare testing data
    print("[INFO] Preparing testing data...")
    X_test, y_test = prepare_data(testing_path, log_interval=100)
    print(f"[DEBUG] Testing data shape: {X_test.shape}, Labels: {y_test.shape}")

    # Train SVM model
    print("[INFO] Training the model...")
    model = SVC(kernel="linear", probability=True, random_state=42)
    model.fit(X_train, y_train)
    print("[DEBUG] Model training completed.")

    # Use validation set to monitor overfitting and tune hyperparameters
    print("[INFO] Evaluating on the validation set...")
    predictions_val = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, predictions_val)
    print(f"[INFO] Validation Accuracy: {val_accuracy * 100:.2f}%")
    

    # Evaluate the model on the test set using the `evaluate_model` function
    print("[INFO] Evaluating the model on the test set...")
    predictions_test = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions_test)
    print(f"[INFO] Test Accuracy: {test_accuracy * 100:.2f}%")
    print("[INFO] Evaluating the model on the test set with step-by-step accuracy tracking...")

    predictions, final_accuracy, intermediate_accuracies = evaluate_model(model, X_test, y_test)

    # Final accuracy on test set
    print(f"[INFO] Final Test Accuracy: {final_accuracy * 100:.2f}%")

    # Optionally, print intermediate accuracies at specific intervals
    for i, (processed_count, accuracy) in enumerate(intermediate_accuracies):
        print(f"[DEBUG] After processing {processed_count} test samples, accuracy: {accuracy * 100:.2f}%")

    # Print classification report for the test set
    print("[INFO] Classification Report on Test Set:")
    print(classification_report(y_test, predictions))

    # Save the model
    save_model(model, "lbp_model.pkl")
