import os
import time
import base64
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from typing import Dict, Any
import numpy as np
import cv2
from threading import Lock
from glint_detection_movement import detect_glints

# Initialize FastAPI app
app = FastAPI()

# Global lock to ensure frame rate limiting
frame_lock = Lock()
last_frame_time = time.time()

# Default frame rate (frames per second)
frame_rate = int(os.getenv("FRAME_RATE", 2))  # Default is 2 frames per second

# Helper function to convert image to base64
def image_to_base64(img: np.ndarray) -> str:
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

# Endpoint to change frame rate (for convenience in testing or adjustment)
@app.post("/set_frame_rate/")
async def set_frame_rate(rate: int):
    global frame_rate
    if rate < 1:
        raise HTTPException(status_code=400, detail="Frame rate must be at least 1.")
    frame_rate = rate
    return {"message": f"Frame rate set to {frame_rate} fps."}

# Endpoint for glint detection
@app.post("/detect_glints/")
async def detect_glints_endpoint(file: UploadFile = File(...), include_combined_image: bool = Query(False)) -> Dict[str, Any]:
    global last_frame_time, frame_rate
    

    # Only allow the configured frame rate (e.g., 2 frames per second)
    with frame_lock:
        current_time = time.time()
        if current_time - last_frame_time < (1 / frame_rate):
            return {"message": f"Frame rate too high. Please try again after {round(1 / frame_rate, 2)} seconds."}
        last_frame_time = current_time

    # Read the uploaded image (frame)
    image_bytes = await file.read()

    # Check if the file is a valid image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Handle invalid image decoding
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image format.")

    # Call the detect_glints function here with the frame (img)
    results = detect_glints(img)

    # Prepare the response dictionary
    response = {
        "glints_detected": results['glints_detected'],
        "real_glints_count": results['real_glints_count'],
        "fake_glints_count": results['fake_glints_count'],
        "decision": results['decision'],
        "liveness_score": results['liveness_score'],
        "faces_found": results['faces_found'],
        "combined_image": image_to_base64(results['combined_glints_img']) if include_combined_image else None
    }

    return response

# To run the FastAPI server with Uvicorn:
# uvicorn service:app --reload
