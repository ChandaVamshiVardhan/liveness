from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
import numpy as np
from typing import Dict
import cv2
import io
import logging
from typing import Dict, List
from typing import Dict, Any
from lbp_module import extract_lbp_features_from_cells, load_model
from shadow_analysis import shadow_analysis
from glint_reflection_color import detect_reflections_color
from glint_reflection import detects_glints
from fastapi.middleware.cors import CORSMiddleware
import base64
from fastapi import HTTPException, UploadFile, File, Query

# from glint_detection_movement import detect_glints_movement
from typing import Dict, Any
from io import BytesIO
import config

def image_to_base64(image: cv2.Mat) -> str:
    if image is not None:
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')
    return None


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
    description="API for spoof detection using LBP, shadow analysis, and glint/reflection detection",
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
    

@app.post("/LBP/", 
    response_model=Dict[str, Dict[str, Any]],  
    summary="Detect if an image is real or spoofed using LBP and detect glints/reflections with shadow analysis",
    description="Upload an image to check if it's a real face or a spoof attempt using LBP features, glints/reflection detection, and shadow analysis"
)
async def LBP(file: UploadFile = File(...), color: str = Query(None, alias="reference_color")):
    try:
        # Step 1: Process the uploaded image
        image = await process_image_upload(file)
        
        # Step 2: Convert to grayscale and resize for LBP
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(gray, (200, 200))
        
        # Step 3: Extract LBP features
        features = extract_lbp_features_from_cells(
            face_resized,
            image_name=file.filename,
            grid_size=(7, 7),
            radius=3
        )
        
        if features is None:
            logging.error("No face detected in the image during LBP feature extraction")
            raise HTTPException(status_code=400, detail="No face detected in the image")
        
        # Step 4: Make prediction using LBP model
        features = features.reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        confidence_real = probability[1] 
        confidence_fake = probability[0]
        confidence = probability[1] if prediction == 1 else probability[0]
        
        # Step 5: Detect glints and reflections using the shadow analysis module
        reference_color = None
        if color:
            try:
                reference_color = tuple(map(int, color.split(',')))
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid color format. Use 'R,G,B' format.")
        
        
        # Step 7: Combine results into a final response
        return {
            "LBP Algorithm": {
                "Prediction": "Real" if prediction == 1 else "Fake",
                "Confidence Real": f"{confidence_real:.2%}",
                "Confidence Fake": f"{confidence_fake:.2%}",
                "Threshold": "0.5",
                "Score": f"{confidence_real:.2f}"
            }
        }


    except Exception as e:
        logging.error(f"Error in detect_spoof: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
        
@app.post("/detect-spoof/", 
    response_model=Dict[str, Dict[str, Any]],  
    summary="Detect if an image is real or spoofed using LBP and detect glints/reflections with shadow analysis",
    description="Upload an image to check if it's a real face or a spoof attempt using LBP features, glints/reflection detection, and shadow analysis"
)
async def detect_spoof(file: UploadFile = File(...), color: str = Query(None, alias="reference_color"), send_debug_images: bool = Query(False, description="Send debug images in the response")):
    try:
        # Step 1: Process the uploaded image
        image = await process_image_upload(file)
        
        # Step 2: Convert to grayscale and resize for LBP
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(gray, (200, 200))
        
        # Step 3: Extract LBP features
        features = extract_lbp_features_from_cells(
            face_resized,
            image_name=file.filename,
            grid_size=(7, 7),
            radius=3
        )
        
        if features is None:
            logging.error("No face detected in the image during LBP feature extraction")
            raise HTTPException(status_code=400, detail="No face detected in the image")
        
        # Step 4: Make prediction using LBP model
        features = features.reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        confidence_real = probability[1] 
        confidence_fake = probability[0]
        confidence = probability[1] if prediction == 1 else probability[0]
        
        # Step 5: Detect glints and reflections using the shadow analysis module
        reference_color = None
        if color:
            try:
                reference_color = tuple(map(int, color.split(',')))
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid color format. Use 'R,G,B' format.")
        
        glint_results = detects_glints(image)

        color_results = detect_reflections_color(image, reference_color=reference_color)

        if(config.send_debug_images == True or send_debug_images == True):
            real_glints_image_base64 = image_to_base64(glint_results.get('real_glints_img', None))
            fake_glints_image_base64 = image_to_base64(glint_results.get('fake_glints_img', None))

            reflection_image_base64 = image_to_base64(color_results.get('reflection_image', None))
            color_image_base64 = image_to_base64(color_results.get('color_image', None))
            combined_image_base64 = image_to_base64(color_results.get('combined_image', None))
        else:
            real_glints_image_base64 = None
            fake_glints_image_base64 = None
            reflection_image_base64 = None
            color_image_base64 = None
            combined_image_base64 = None


        # Step 6: Analyze shadows in the image (shadow analysis)
        shadow_results = shadow_analysis(image)
        
        # Step 7: Combine results into a final response
        return {
            "LBP Algorithm": {
                "Prediction": "Real" if prediction == 1 else "Fake",
                "Confidence Real": f"{confidence_real:.2%}",
                "Confidence Fake": f"{confidence_fake:.2%}",
                "Threshold": "0.5",
                "Score": f"{confidence_real:.2f}"
            },
                "Glints Analysis": {
                    "Glints Detected": glint_results['glints_detected'],
                    "Glint Details": glint_results.get('glint_details', []),  
                    "Real Glints": glint_results['real_glints_count'],
                    "Fake Glints": glint_results['fake_glints_count'],
                    "Score": glint_results['overall_score_glints'],
                    "Real Gints Image (Base64)": real_glints_image_base64,  # Include the base64 image here
                    "Fake Glints Image (Base64)": fake_glints_image_base64,  # Include the base64 image here
                    "Threshold": '0.5'
                },
                "Reflections Analysis": {
                    "Reflection Detected": color_results['reflection_detected'],
                    "Reflection Details": color_results.get('reflection_details', []),  
                    "Real Reflections": color_results['real_reflections_count'],
                    "Fake Reflections": color_results['fake_reflections_count'],
                    "Score": color_results['overall_score_reflections'],
                    "Reflection Image (Base64)": reflection_image_base64,  # Include the base64 image here
                
            
    
                    "Threshold": '0.5'
                },
                "Flash Analysis":{
                    "Color Image (Base64)": color_image_base64,  # Include the base64 color image here
                    "Combined Image (Base64)": combined_image_base64,  # Include the base64 combined image here
                    "Detected Colors": color_results.get('detected_colors',[]),
                    "Score": color_results['color_match_score'],
                    "Detected Colors": color_results.get('detected_colors',[]),
                    "Threshold": '0.5'
                },
            "Shadow Analysis": shadow_results  # Include the shadow analysis results in the response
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
            
        return {
            "Shadow Analysis" : results
        }      
        
    except Exception as e:
        logging.error(f"Error in analyze_shadows: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# @app.post("/detect-glints-movements/",
#           response_model=Dict[str, Any],
#     summary="Detect glints and reflections in a single image",
#     description="Upload an image to detect glints and specular reflections in the face region"
# )
# async def detect_glints_movements(file: UploadFile = File(...), send_debug_images: bool = Query(False, description="Send debug images in the response")):
#     image = await process_image_upload(file)
   
    
#     results = detect_glints_movement(image)
    
#     response = {
#         "glints_detected": results['glints_detected'],
#         "real_glints_count": results['real_glints_count'],
#         "fake_glints_count": results['fake_glints_count'],
#         "decision": results['decision'],
#         "liveness_score": results['liveness_score'],
#         "faces_found": results['faces_found'],
#         "combined_image": image_to_base64(results['combined_glints_img']) if send_debug_images else None
#     }

    # return response    
@app.post("/detect-glints/",
    response_model=Dict[str, object],
    summary="Detect glints and reflections",
    description="Upload an image to detect glints and specular reflections in the face region"
)
async def detect_glints(file: UploadFile = File(...), color: str = Query(None, alias="reference_color")):
    try:
        image = await process_image_upload(file)
        
        # If color is provided, process it; otherwise, use None
        reference_color = None
        if color:
            try:
                reference_color = tuple(map(int, color.split(',')))
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid color format. Use 'R,G,B' format.")
        
        # Get results dictionary from detection function
        results = detects_glints(image)
        
        return {
            "Glints Analysis": {
                "Glints Detected": results['glints_detected'],
                "Glint Details": results.get('glint_details', []),  
                "Real Glints": results['real_glints_count'],
                "Fake Glints": results['fake_glints_count'],
                "Score": results['overall_score_glints'],
                "Threshold": '0'
            },
            # "Reflections": {
            #     "reflection_detected": results['reflection_detected'],
            #     "reflection_details": results.get('reflection_details', []),  
            #     "real_reflections": results['real_reflections_count'],
            #     "fake_reflections": results['fake_reflections_count'],
            #     "score": results['overall_score_reflections'],
            #     "threshold": '0'
            # },
            # "Color": {
            #     "Overall Color Match Score": results['color_match_score'],
            #     "Detected Colors:": results.get('detected_colors', []),
            #     "Threshold": '0'
            # }
        }
        
    except Exception as e:
        logging.error(f"Error in detect_glints: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
                   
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
                "/detect-glints/"
            ]
        }
    except Exception as e:
        logging.error(f"Error in root endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)    

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
