import os
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
import joblib
from typing import List
import uvicorn
from pydantic import BaseModel
import warnings
from lbp_effic_module_b import extract_lbp_features, detect_face_and_align

app = FastAPI(title="Liveness Detection API",
             description="API for detecting fake/real faces using ensemble LBP-SVM models")

# Configuration
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lbp_svm_models_combined_5")  # Directory containing .pkl model files
TARGET_SIZE = 224  # Target size for face alignment
SIGMOID_TEMP = 0.5  # Temperature for sigmoid normalization

# Create temporary directories for processing
TEMP_DIR = "temp_processing"
TEMP_BBOX_DIR = os.path.join(TEMP_DIR, "bbox")
TEMP_CROP_DIR = os.path.join(TEMP_DIR, "crop")
TEMP_LANDMARK_DIR = os.path.join(TEMP_DIR, "landmark")

os.makedirs(TEMP_BBOX_DIR, exist_ok=True)
os.makedirs(TEMP_CROP_DIR, exist_ok=True)
os.makedirs(TEMP_LANDMARK_DIR, exist_ok=True)

class PredictionResponse(BaseModel):
    prediction: str
    confidence_scores: dict
    status: str
    error: str = None

def sigmoid(x, temp=1.0):
    t = max(temp, 1e-6)
    return 1.0 / (1.0 + np.exp(-x / t))

def decision_margin_for_class1(model, raw_score):
    try:
        classes = getattr(model, "classes_", None)
        if classes is not None and len(classes) == 2:
            return raw_score if classes[1] == 1 else -raw_score
    except Exception:
        pass
    return raw_score

def load_models(models_dir: str) -> List[dict]:
    """Load all .pkl models from the directory"""
    models = []
    for f in os.listdir(models_dir):
        if f.lower().endswith(".pkl"):
            try:
                path = os.path.join(models_dir, f)
                m = joblib.load(path)
                m_type = str(type(m)).lower()
                is_gpu = ("cuml" in m_type) or ("rapids" in m_type)
                models.append({"path": path, "model": m, "gpu": is_gpu})
            except Exception as e:
                warnings.warn(f"Failed to load model {f}: {e}")
    return models

def model_predict_score(mdict, feature_vec, temp):
    """Get prediction and scores from a single model"""
    m = mdict["model"]
    is_gpu = mdict["gpu"]

    # Skip GPU models if CUDA not available
    if is_gpu:
        try:
            import cudf
            X = cudf.DataFrame([feature_vec.astype(np.float32)])
        except Exception:
            return None, None, None, False
    else:
        X = feature_vec.reshape(1, -1)

    try:
        # Get prediction
        p = m.predict(X)
        if is_gpu:
            p = p.to_numpy()
        pred = int(p[0])

        # Get decision score
        df = m.decision_function(X)
        if is_gpu:
            df = df.to_numpy()
        raw = float(df[0])
        margin = decision_margin_for_class1(m, raw)
        norm = sigmoid(margin, temp=temp)
        return pred, margin, norm, True

    except Exception:
        try:
            # Fallback to manual scoring for sklearn-like models
            coef_ = getattr(m, "coef_", None)
            intercept_ = getattr(m, "intercept_", None)
            if coef_ is not None and intercept_ is not None and not is_gpu:
                raw = float(np.dot(feature_vec, coef_.ravel()) + intercept_.ravel()[0])
                margin = decision_margin_for_class1(m, raw)
                norm = sigmoid(margin, temp=temp)
                return pred, margin, norm, True
        except Exception:
            pass

    return None, None, None, False

# Load models at startup
models = load_models(MODELS_DIR)
if not models:
    raise RuntimeError("No models could be loaded from the models directory")

@app.post("/predict", response_model=PredictionResponse)
async def predict_liveness(file: UploadFile = File(...)):
    """
    Predict whether an uploaded face image is real or fake
    """
    try:
        # Read and process the uploaded image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            return PredictionResponse(
                prediction="ERROR",
                confidence_scores={},
                status="error",
                error="Could not read image"
            )

        # Process image through face detection and alignment
        aligned, aux_features = detect_face_and_align(
            image, 
            file.filename,
            "unknown",
            (TEMP_BBOX_DIR, TEMP_CROP_DIR, TEMP_LANDMARK_DIR),
            target_size=TARGET_SIZE
        )

        if aligned is None:
            return PredictionResponse(
                prediction="ERROR",
                confidence_scores={},
                status="error",
                error="Face detection or alignment failed"
            )

        # Extract LBP features and combine with auxiliary features
        lbp = extract_lbp_features(aligned)
        combined = np.concatenate([lbp, aux_features]).astype(np.float32)

        # Get predictions from all models
        per_model_margins = []
        per_model_norms = []
        used_models = 0

        for md in models:
            _, margin, norm, used = model_predict_score(md, combined, SIGMOID_TEMP)
            if used:
                used_models += 1
                per_model_margins.append(margin)
                per_model_norms.append(norm)

        if used_models == 0:
            return PredictionResponse(
                prediction="ERROR",
                confidence_scores={},
                status="error",
                error="No models provided usable predictions"
            )

        # Calculate aggregate scores
        avg_raw = float(np.mean(per_model_margins))
        avg_norm = float(np.mean(per_model_norms))
        combined_norm = float(sigmoid(avg_raw, temp=SIGMOID_TEMP))

        # Make final prediction
        # Use combined normalized score (most stable) for prediction
        prediction = "REAL" if combined_norm >= 0.5 else "FAKE"

        # Return prediction and confidence scores
        confidence_scores = {
            "raw_score": float(avg_raw),
            "avg_normalized_score": float(avg_norm),
            "combined_normalized_score": float(combined_norm)
        }

        return PredictionResponse(
            prediction=prediction,
            confidence_scores=confidence_scores,
            status="success"
        )

    except Exception as e:
        return PredictionResponse(
            prediction="ERROR",
            confidence_scores={},
            status="error",
            error=str(e)
        )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
