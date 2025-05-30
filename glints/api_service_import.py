from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import uuid
from datetime import datetime
import os
import cv2
import numpy as np
import base64
import pandas as pd
import redis
import pickle
from glints_movement_hnpb import GlintDetector
from typing import Optional
import time

app = FastAPI(title="Glints Processing API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create directories
REALTIME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_sessions")
os.makedirs(REALTIME_DIR, exist_ok=True)

# Redis connection
redis_client = redis.Redis(host='localhost', port=6379, db=0)

# Initialize detector
detector = GlintDetector()

class SessionResponse(BaseModel):
    session_id: str
    status: str
    message: str

class RealTimeSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.session_dir = os.path.join(REALTIME_DIR, session_id)
        os.makedirs(self.session_dir, exist_ok=True)
        self.frame_count = 0
        self.data_rows = []
        self.excel_file = os.path.join(self.session_dir, f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
        self.is_active = True
        self.created_at = datetime.now()
        self.status = "active"
        self.results = None
        self.last_frame_time = time.time()
        self.frame_times = []
        
        # Save initial session state to Redis
        self.save_to_redis()

    def save_to_redis(self):
        """Save session state to Redis"""
        session_data = {
            'frame_count': str(self.frame_count),
            'data_rows': pickle.dumps(self.data_rows),
            'is_active': str(self.is_active),
            'created_at': self.created_at.isoformat(),
            'status': self.status,
            'results': pickle.dumps(self.results) if self.results else None,
            'last_frame_time': str(self.last_frame_time),
            'frame_times': pickle.dumps(self.frame_times)
        }
        redis_client.hset(f"session:{self.session_id}", mapping=session_data)
        redis_client.expire(f"session:{self.session_id}", 90)  # Expire after 90 seconds

    @classmethod
    def load_from_redis(cls, session_id):
        """Load session state from Redis"""
        session_data = redis_client.hgetall(f"session:{session_id}")
        if not session_data:
            return None

        session = cls(session_id)
        session.frame_count = int(session_data[b'frame_count'].decode())
        session.data_rows = pickle.loads(session_data[b'data_rows'])
        session.is_active = session_data[b'is_active'] == b'True'
        session.created_at = datetime.fromisoformat(session_data[b'created_at'].decode())
        session.status = session_data[b'status'].decode()
        session.last_frame_time = float(session_data[b'last_frame_time'].decode())
        session.frame_times = pickle.loads(session_data[b'frame_times'])
        if session_data[b'results']:
            session.results = pickle.loads(session_data[b'results'])
        return session

    def get_current_fps(self):
        """Calculate current FPS based on recent frame times"""
        current_time = time.time()
        self.frame_times.append(current_time)
        
        # Keep only last 30 frame times for FPS calculation
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        
        if len(self.frame_times) < 2:
            return 0
        
        # Calculate average time between frames
        time_diffs = [self.frame_times[i] - self.frame_times[i-1] for i in range(1, len(self.frame_times))]
        avg_time = sum(time_diffs) / len(time_diffs)
        
        return 1.0 / avg_time if avg_time > 0 else 0

    def process_frame(self, frame):
        try:
            # Load previous state from Redis
            prev_state = redis_client.hgetall(f"state:{self.session_id}")
            if prev_state:
                prev_state = {
                    'prev_gray': pickle.loads(prev_state[b'prev_gray']) if prev_state[b'prev_gray'] else None,
                    'prev_real_glints': pickle.loads(prev_state[b'prev_real_glints']) if prev_state[b'prev_real_glints'] else None,
                    'prev_eye_centers': pickle.loads(prev_state[b'prev_eye_centers']) if prev_state[b'prev_eye_centers'] else None,
                    'movement_history': pickle.loads(prev_state[b'movement_history']) if prev_state[b'movement_history'] else None,
                    'blink_counter': int(prev_state[b'blink_counter'].decode()),
                    'total_blinks': int(prev_state[b'total_blinks'].decode())
                }
            else:
                prev_state = {
                    'prev_gray': None,
                    'prev_real_glints': None,
                    'prev_eye_centers': None,
                    'movement_history': None,
                    'blink_counter': 0,
                    'total_blinks': 0
                }

            # Process frame using detector
            results = detector.detect_glints_movement(
                frame,
                prev_gray=prev_state['prev_gray'],
                prev_real_glints=prev_state['prev_real_glints'],
                prev_eye_centers=prev_state['prev_eye_centers'],
                movement_history=prev_state['movement_history'],
                blink_counter=prev_state['blink_counter'],
                total_blinks=prev_state['total_blinks']
            )
            
            # Save next state to Redis
            next_state = results['next_state']
            state_data = {
                'prev_gray': pickle.dumps(next_state['prev_gray']) if next_state['prev_gray'] is not None else None,
                'prev_real_glints': pickle.dumps(next_state['prev_real_glints']) if next_state['prev_real_glints'] is not None else None,
                'prev_eye_centers': pickle.dumps(next_state['prev_eye_centers']) if next_state['prev_eye_centers'] is not None else None,
                'movement_history': pickle.dumps(next_state['movement_history']),
                'blink_counter': str(next_state['blink_counter']),
                'total_blinks': str(next_state['total_blinks'])
            }
            redis_client.hset(f"state:{self.session_id}", mapping=state_data)
            redis_client.expire(f"state:{self.session_id}", 90)  # Expire after 90 seconds
            
            # Calculate current FPS
            current_fps = self.get_current_fps()
            
            # Save frame image
            frame_filename = os.path.join(self.session_dir, f"frame_{self.frame_count + 1}.jpg")
            cv2.imwrite(frame_filename, results["combined_glints_img"])
            
            # Store frame data
            self.data_rows.append({
                "Frame": self.frame_count + 1,
                "Timestamp (sec)": round(self.frame_count / current_fps if current_fps > 0 else 0, 2),
                "FPS": round(current_fps, 2),
                "Faces Found": results['faces_found'],
                "Glints Detected": results['glints_detected'],
                "Real Glints": results['real_glints_count'],
                "Fake Glints": results['fake_glints_count'],
                "Glint Movements": results['glint_movements'],
                "Liveness Score (%)": results['liveness_score'],
                "Decision": results['decision'],
                "blink_detected": results['blink_detected'],
                "blink_count": results['blink_count'],
            })
            
            self.frame_count += 1
            self.last_frame_time = time.time()
            
            # Save updated state to Redis
            self.save_to_redis()
            
            return results
            
        except Exception as e:
            print(f"Error processing frame: {str(e)}")
            return None

    def save_results(self):
        if self.data_rows:
            df = pd.DataFrame(self.data_rows)
            df.to_excel(self.excel_file, index=False)
            self.results = {
                "total_frames_processed": self.frame_count,
                "output_folder": self.session_dir,
                "excel_file": self.excel_file,
                "session_timestamp": self.created_at.isoformat(),
                "average_fps": round(sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0, 2)
            }
            # Save final state to Redis
            self.save_to_redis()
            return self.excel_file
        return None

    def get_status(self):
        return {
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "frame_count": self.frame_count,
            "is_active": self.is_active,
            "current_fps": round(self.get_current_fps(), 2)
        }

@app.post("/start-session")
async def start_session():
    """Start a new processing session"""
    session_id = str(uuid.uuid4())
    session = RealTimeSession(session_id)
    
    return SessionResponse(
        session_id=session_id,
        status="active",
        message="Session started successfully"
    )

@app.websocket("/ws/process/{session_id}")
async def process_frame(websocket: WebSocket, session_id: str):
    """Process frames from Android app"""
    await websocket.accept()
    
    # Load session from Redis
    session = RealTimeSession.load_from_redis(session_id)
    if not session:
        await websocket.close(code=4004, reason="Session not found")
        return
    
    try:
        while session.is_active:
            try:
                # Receive frame data
                data = await websocket.receive_text()
                
                # Handle stop command
                if data == "stop":
                    session.is_active = False
                    break
                
                # Decode base64 image
                try:
                    # Remove data URL prefix if present
                    if "base64," in data:
                        data = data.split("base64,")[1]
                    
                    # Decode base64 to image
                    img_data = base64.b64decode(data)
                    nparr = np.frombuffer(img_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    if frame is not None:
                        # Process frame
                        results = session.process_frame(frame)
                        
                        if results:
                            # Send results back to client
                            await websocket.send_json({
                                "frame_number": session.frame_count,
                                "liveness_score": results['liveness_score'],
                                "decision": results['decision'],
                                "blink_detected": results['blink_detected'],
                                "blink_count": results['blink_count'],
                                "current_fps": round(session.get_current_fps(), 2)
                            })
                    
                except Exception as e:
                    print(f"Error processing frame: {str(e)}")
                    await websocket.send_json({"error": str(e)})
                    
            except WebSocketDisconnect:
                print("Client disconnected")
                break
                
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
    finally:
        # Save results and cleanup
        session.save_results()
        session.status = "completed"
        session.is_active = False
        session.save_to_redis()
        
        # Clean up state from Redis
        redis_client.delete(f"state:{session_id}")

@app.post("/stop-session/{session_id}")
async def stop_session(session_id: str):
    """Stop an active session"""
    session = RealTimeSession.load_from_redis(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session.is_active = False
    session.status = "completed"
    session.save_results()
    session.save_to_redis()
    
    # Clean up state from Redis
    redis_client.delete(f"state:{session_id}")
    
    return {"message": "Session stopped successfully"}

@app.get("/session/{session_id}")
async def get_session_status(session_id: str):
    """Get status of a session"""
    session = RealTimeSession.load_from_redis(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return JSONResponse(content=session.get_status())

@app.get("/session/{session_id}/results")
async def get_session_results(session_id: str):
    """Get results of a completed session"""
    session = RealTimeSession.load_from_redis(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    if session.status != "completed":
        raise HTTPException(status_code=400, detail="Processing not completed")
    
    if not session.results:
        session.save_results()
    
    return JSONResponse(content=session.results)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 