from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import io
from typing import Dict, List
from lbp_module import extract_lbp_features_from_cells, load_model
from shadow_analysis import shadow_analysis
from glint_reflection import detect_glints_and_reflections


app = FastAPI(
    title="Face Analysis API",
    description="API for spoof detection using LBP, shadow analysis, and glint/reflection detection",
    version="1.0.0"
)

# Load the LBP model at startup
model = load_model("lbp_model.pkl")
if model is None:
    raise RuntimeError("Model not found. Please train the model first.")

async def process_image_upload(file: UploadFile) -> np.ndarray:
    """Helper function to process uploaded images"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
            
        return image
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.post("/detect-spoof/", 
    response_model=Dict[str, str],
    summary="Detect if an image is real or spoofed using LBP",
    description="Upload an image to check if it's a real face or a spoof attempt using LBP features"
)
async def detect_spoof(file: UploadFile = File(...)):
    image = await process_image_upload(file)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_resized = cv2.resize(gray, (200, 200))
    
    features = extract_lbp_features_from_cells(
        face_resized,
        image_name=file.filename,
        grid_size=(7, 7),
        radius=3
    )
    
    if features is None:
        raise HTTPException(status_code=400, detail="No face detected in the image")
        
    features = features.reshape(1, -1)
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    confidence = probability[1] if prediction == 1 else probability[0]
    
    return {
        "prediction": "Real" if prediction == 1 else "Fake",
        "confidence": f"{confidence:.2%}"
    }

@app.post("/analyze-shadows/",
    response_model=Dict[str, float],
    summary="Analyze shadows in facial image",
    description="Upload an image to analyze shadow patterns in the face region"
)
async def analyze_shadows(file: UploadFile = File(...)):
    """
    Endpoint to analyze shadows in a facial image
    
    Parameters:
    - file: Image file to analyze (jpg, jpeg, png)
    
    Returns:
    - Dictionary containing shadow analysis metrics
    """
    try:
        image = await process_image_upload(file)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect face
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        
        if len(faces) == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image")
            
        shadow_ratios = []
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            _, thresh = cv2.threshold(face_roi, 60, 255, cv2.THRESH_BINARY_INV)
            shadow_ratio = float(np.sum(thresh == 255) / (w * h))
            shadow_ratios.append(shadow_ratio)
            
        return {
            "shadow_ratio": shadow_ratios[0] * 100,  # Convert to percentage
            "number_of_faces_detected": len(faces)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-glints/",
    response_model=Dict[str, object],
    summary="Detect glints and reflections",
    description="Upload an image to detect glints and specular reflections in the face region"
)
async def detect_glints(file: UploadFile = File(...)):
    """
    Endpoint to detect glints and reflections in a facial image
    
    Parameters:
    - file: Image file to analyze (jpg, jpeg, png)
    
    Returns:
    - Dictionary containing glint and reflection detection results
    """
    try:
        image = await process_image_upload(file)
        
        glints_detected, reflection_detected, glint_details = detect_glints_and_reflections(image)
        
        return {
            "glints_detected": glints_detected,
            "reflection_detected": reflection_detected,
            "glint_details": glint_details,
            # "analysis_summary": {
            #     "total_glints": len(glint_details),
            #     "has_reflections": reflection_detected
            # }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", 
    response_model=Dict[str, str],
    summary="API Status",
    description="Check if the API is running and the model is loaded"
)
async def root():
    """Root endpoint to check API status"""
    return {
        "status": "API is running",
        "model_loaded": "true",
        "available_endpoints": [
            "/detect-spoof/",
            "/analyze-shadows/",
            "/detect-glints/"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)