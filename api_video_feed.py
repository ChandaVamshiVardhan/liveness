from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from flask import jsonify
import numpy as np
import cv2
import io
import logging
from typing import Dict, List
from lbp_module import extract_lbp_features_from_cells, load_model
from shadow_analysis import shadow_analysis
from glint_reflection import detect_glints_and_reflections

# Configure logging
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('api_errors.log'),
        logging.StreamHandler()
    ]
)

app = FastAPI(
    title="Face Analysis API",
    description="API for spoof detection using LBP, shadow analysis, glint/reflection detection, and live video feed",
    version="1.0.0"
)

# Load the LBP model at startup
try:
    model = load_model("lbp_model.pkl")
    if model is None:
        logging.error("Model not found. Please train the model first.")
        raise RuntimeError("Model not found. Please train the model first.")
except Exception as e:
    logging.error(f"Error loading model: {str(e)}", exc_info=True)
    raise

async def process_image_upload(file: UploadFile) -> np.ndarray:
    """Helper function to process uploaded images"""
    if not file.content_type.startswith('image/'):
        logging.error(f"Invalid file type: {file.content_type}")
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            logging.error("Failed to decode image")
            raise HTTPException(status_code=400, detail="Invalid image format")
            
        return image
    except Exception as e:
        logging.error(f"Error processing image upload: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.post("/detect-spoof/", 
    response_model=Dict[str, str],
    summary="Detect if an image is real or spoofed using LBP",
    description="Upload an image to check if it's a real face or a spoof attempt using LBP features"
)
async def detect_spoof(file: UploadFile = File(...)):
    try:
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
            logging.error("No face detected in the image")
            raise HTTPException(status_code=400, detail="No face detected in the image")
            
        features = features.reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        confidence = probability[1] if prediction == 1 else probability[0]
        
        return {
            "prediction": "Real" if prediction == 1 else "Fake",
            "confidence": f"{confidence:.2%}"
        }
    except Exception as e:
        logging.error(f"Error in detect_spoof: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-shadows/",
    response_model=Dict[str, object],
    summary="Analyze shadows in facial image",
    description="Upload an image to analyze shadow patterns in the face region"
)
async def analyze_shadows(file: UploadFile = File(...)):
    try:
        image = await process_image_upload(file)
        results = shadow_analysis(image)
        
        if results is None:
            logging.error("No face detected in the image during shadow analysis")
            raise HTTPException(status_code=400, detail="No face detected in the image")
            
        return results
        
    except Exception as e:
        logging.error(f"Error in analyze_shadows: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-glints/",
    response_model=Dict[str, object],
    summary="Detect glints and reflections",
    description="Upload an image to detect glints and specular reflections in the face region"
)
async def detect_glints(file: UploadFile = File(...)):
    try:
        image = await process_image_upload(file)
        
        # Get the results dictionary directly
        results = detect_glints_and_reflections(image)
        
        # Return the results dictionary which contains all the necessary information
        return {
            "glints_detected": results['glints_detected'],
            "reflection_detected": results['reflection_detected'],
            "glint_details": results['glint_details'],
            "faces_found": results['faces_found'],
            "face_classification": results['face_classification']
        }
        
    except Exception as e:
        logging.error(f"Error in detect_glints: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/video-feed/",
    summary="Live video feed with face alignment",
    description="Stream live video feed with face alignment and detection"
)
async def video_feed():
    """Generate frames for live video feed with face alignment"""
    def generate_frames():
        # Initialize face cascade classifier
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        camera = cv2.VideoCapture(0)
        
        # Define the target box dimensions and position
        frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        box_width = int(frame_width * 0.5)
        box_height = int(frame_height * 0.6)
        box_x = (frame_width - box_width) // 2
        box_y = (frame_height - box_height) // 2
        
        while True:
            success, frame = camera.read()
            if not success:
                break
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            # Draw target box
            cv2.rectangle(frame, (box_x, box_y), 
                         (box_x + box_width, box_y + box_height), 
                         (0, 255, 0), 2)
            
            face_aligned = False
            for (x, y, w, h) in faces:
                # Draw detected face rectangle
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                # Check if face is within target box
                if (x > box_x and y > box_y and 
                    x + w < box_x + box_width and 
                    y + h < box_y + box_height):
                    face_aligned = True
                    cv2.putText(frame, "Face Aligned", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Please align face in the box", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Encode frame to jpeg
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/", 
    response_model=Dict[str, str],
    summary="API Status",
    description="Check if the API is running and the model is loaded"
)
async def root():
    try:
        return {
            "status": "API is running",
            "model_loaded": "true",
            "available_endpoints": [
                "/detect-spoof/",
                "/analyze-shadows/",
                "/detect-glints/",
                "/video-feed/"
            ]
        }
    except Exception as e:
        logging.error(f"Error in root endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/check_liveness", response_model=Dict[str, str], summary="Liveness check", description="Perform a simple liveness check")
async def check_liveness():
    # This is a simple placeholder - you would implement actual liveness detection here
    return {"status": "success", "message": "Liveness check complete"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)