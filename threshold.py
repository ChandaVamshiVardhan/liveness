import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from lbp_module import prepare_data  # Ensure this is correctly imported if needed

def evaluate_model_with_threshold(model, X_test, y_test, threshold=0.5):
    """
    Evaluate the model with a threshold on the predicted probabilities.

    Args:
    - model: The trained model (SVM model in this case).
    - X_test: Test data features.
    - y_test: Ground truth labels.
    - threshold: The threshold value to classify predictions.

    Returns:
    - predictions: A list of predictions (Real or Fake).
    - accuracy: Accuracy score of the predictions.
    """
    predictions = []
    probabilities = model.predict_proba(X_test)  # Get predicted probabilities for each class

    for prob in probabilities:
        # Apply the threshold to classify the sample
        prediction = 1 if prob[1] >= threshold else 0  # 1 for "Real", 0 for "Fake"
        predictions.append(prediction)

    # Calculate accuracy and print classification report
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions))

    return predictions, accuracy


if __name__ == "__main__":
    # Load the pre-trained model
    model = joblib.load("lbp_model.pkl")
    if model is None:
        print("No model found. Please train the model first.")
        exit()

    # Load your test data (replace 'test_path' with the actual path to your test data)
    test_path = "images/testing"  # Example path to your testing dataset
    X_test, y_test = prepare_data(test_path,100)  # Ensure you have your prepare_data function to load test data

    # Set the threshold (e.g., 0.5)
    threshold = 0.5

    # Evaluate the model with the threshold
    predictions, accuracy = evaluate_model_with_threshold(model, X_test, y_test, threshold)
