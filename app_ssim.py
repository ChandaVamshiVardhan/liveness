# import os
# import joblib
# import uvicorn
# from fastapi import FastAPI, UploadFile, File
# from pydantic import BaseModel
# import cv2
# import numpy as np

# app = FastAPI()

# # ✅ Change this to your actual model file
# MODEL_PATH = r"C:\Users\Admin\pr1\lbp_gpu_model_fold_22.pkl"

# model = None

# # Load the model on startup
# if os.path.exists(MODEL_PATH):
#     print("✅ Loading model...")
#     model = joblib.load(MODEL_PATH)
#     print("✅ Model loaded successfully.")
# else:
#     print(f"❌ Model not found at {MODEL_PATH}. Please check the path.")

# @app.post("/predict")
# async def predict(file: UploadFile = File(...)):
#     if model is None:
#         return {"error": "Model not loaded."}

#     contents = await file.read()
#     nparr = np.frombuffer(contents, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

#     # Preprocess image (resize or feature extraction)
#     img_resized = cv2.resize(img, (128, 128)).flatten().reshape(1, -1)

#     prediction = model.predict(img_resized)[0]
#     score = (
#         model.decision_function(img_resized)[0]
#         if hasattr(model, "decision_function")
#         else float(model.predict_proba(img_resized)[0][1])
#     )

#     return {"prediction": "real" if prediction == 1 else "fake", "score": float(score)}

# if __name__ == "__main__":
#     uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

import io
import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from lbp_ssim_module_b import detect_face_and_align, extract_lbp_features

MODEL_PATH = "lbp_gpu_model_fold_22.pkl"

app = FastAPI()

# Load trained model
try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


# ----------------------------
# 🟢 1. Extract endpoint
# ----------------------------
@app.post("/extract")
async def extract_face(file: UploadFile = File(...)):
    """
    Detect and align the face from the uploaded image and return processed image.
    """
    try:
        image_bytes = await file.read()
        np_img = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_GRAYSCALE)

        if img is None:
            return JSONResponse(content={"error": "Invalid image format"}, status_code=400)

        # Align face
        aligned, _ = detect_face_and_align(img, file.filename, "temp", ("bbox", "crop", "landmarks"))
        if aligned is None:
            return JSONResponse(content={"error": "No face detected"}, status_code=404)

        # Encode aligned image as bytes
        _, buffer = cv2.imencode('.jpg', aligned)
        return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


# ----------------------------
# 🟢 2. Predict endpoint
# ----------------------------
@app.post("/predict")
async def predict_face(file: UploadFile = File(...)):
    """
    Predict if the uploaded face image is real or fake.
    """
    if model is None:
        return JSONResponse(content={"error": "Model not loaded"}, status_code=500)

    try:
        image_bytes = await file.read()
        np_img = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_GRAYSCALE)

        if img is None:
            return JSONResponse(content={"error": "Invalid image format"}, status_code=400)

        # Detect and align face
        aligned, aux_features = detect_face_and_align(img, file.filename, "temp", ("bbox", "crop", "landmarks"))
        if aligned is None:
            return JSONResponse(content={"error": "No face detected"}, status_code=404)

        # Extract features
        lbp_main = extract_lbp_features(aligned)
        feature_vector = np.concatenate([lbp_main, aux_features]).reshape(1, -1)

        # Predict
        prediction = model.predict(feature_vector)[0]
        score = (
            model.decision_function(feature_vector)[0]
            if hasattr(model, "decision_function")
            else model.predict_proba(feature_vector)[:, 1][0]
            if hasattr(model, "predict_proba")
            else 0.0
        )

        return {
            "prediction": "real" if prediction == 1 else "fake",
            "score": float(score)
        }

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.get("/")
async def root():
    return {"message": "Deepfake Detection API is running"}
