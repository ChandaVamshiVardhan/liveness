# from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
# from fastapi.responses import JSONResponse
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# import json
# import uuid
# from datetime import datetime, timedelta
# import os
# import cv2
# import numpy as np
# import base64
# import pandas as pd
# import pickle
# from glints_movement_hnpb import GlintDetector
# from typing import Optional, Dict, Any
# import time

# app = FastAPI(title="Glints Processing API")

# # CORS
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Local memory session stores with expiration
# class MemoryStore:
#     def __init__(self):
#         self._store: Dict[str, Any] = {}
#         self._expiry: Dict[str, datetime] = {}
#         self._default_expiry = timedelta(hours=1)

#     def set(self, key: str, value: Any, expiry: Optional[timedelta] = None) -> None:
#         self._store[key] = value
#         self._expiry[key] = datetime.now() + (expiry or self._default_expiry)

#     def get(self, key: str) -> Optional[Any]:
#         if key in self._store:
#             if datetime.now() > self._expiry[key]:
#                 self.delete(key)
#                 return None
#             return self._store[key]
#         return None

#     def delete(self, key: str) -> None:
#         self._store.pop(key, None)
#         self._expiry.pop(key, None)

#     def cleanup(self) -> None:
#         now = datetime.now()
#         expired_keys = [k for k, v in self._expiry.items() if now > v]
#         for key in expired_keys:
#             self.delete(key)

# # Initialize stores
# SESSION_STORE = MemoryStore()
# SESSION_STATE_STORE = MemoryStore()

# # Session directory
# REALTIME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_sessions")
# os.makedirs(REALTIME_DIR, exist_ok=True)

# # Detector
# detector = GlintDetector()


# class SessionResponse(BaseModel):
#     session_id: str
#     status: str
#     message: str


# class RealTimeSession:
#     def __init__(self, session_id: str):
#         self.session_id = session_id
#         self.session_dir = os.path.join(REALTIME_DIR, session_id)
#         os.makedirs(self.session_dir, exist_ok=True)
#         self.frame_count = 0
#         self.data_rows = []
#         self.excel_file = os.path.join(self.session_dir, f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
#         self.is_active = True
#         self.created_at = datetime.now()
#         self.status = "active"
#         self.results = None
#         self.last_frame_time = time.time()
#         self.frame_times = []
#         self.save_to_memory()

#     def save_to_memory(self):
#         SESSION_STORE.set(self.session_id, self)

#     @classmethod
#     def load_from_memory(cls, session_id):
#         return SESSION_STORE.get(session_id)

#     def get_current_fps(self):
#         current_time = time.time()
#         self.frame_times.append(current_time)
#         if len(self.frame_times) > 30:
#             self.frame_times.pop(0)
#         if len(self.frame_times) < 2:
#             return 0
#         time_diffs = [self.frame_times[i] - self.frame_times[i - 1] for i in range(1, len(self.frame_times))]
#         avg_time = sum(time_diffs) / len(time_diffs)
#         return 1.0 / avg_time if avg_time > 0 else 0

#     def process_frame(self, frame):
#         try:
#             prev_state = SESSION_STATE_STORE.get(self.session_id) or {
#                 'prev_gray': None,
#                 'prev_real_glints': None,
#                 'prev_eye_centers': None,
#                 'movement_history': None,
#                 'blink_counter': 0,
#                 'total_blinks': 0
#             }

#             results = detector.detect_glints_movement(
#                 frame,
#                 prev_gray=prev_state['prev_gray'],
#                 prev_real_glints=prev_state['prev_real_glints'],
#                 prev_eye_centers=prev_state['prev_eye_centers'],
#                 movement_history=prev_state['movement_history'],
#                 blink_counter=prev_state['blink_counter'],
#                 total_blinks=prev_state['total_blinks']
#             )

#             next_state = results['next_state']
#             SESSION_STATE_STORE.set(self.session_id, {
#                 'prev_gray': next_state['prev_gray'],
#                 'prev_real_glints': next_state['prev_real_glints'],
#                 'prev_eye_centers': next_state['prev_eye_centers'],
#                 'movement_history': next_state['movement_history'],
#                 'blink_counter': next_state['blink_counter'],
#                 'total_blinks': next_state['total_blinks']
#             })

#             current_fps = self.get_current_fps()

#             frame_filename = os.path.join(self.session_dir, f"frame_{self.frame_count + 1}.jpg")
#             cv2.imwrite(frame_filename, results["combined_glints_img"])

#             self.data_rows.append({
#                 "Frame": self.frame_count + 1,
#                 "Timestamp (sec)": round(self.frame_count / current_fps if current_fps > 0 else 0, 2),
#                 "FPS": round(current_fps, 2),
#                 "Faces Found": results['faces_found'],
#                 "Glints Detected": results['glints_detected'],
#                 "Real Glints": results['real_glints_count'],
#                 "Fake Glints": results['fake_glints_count'],
#                 "Glint Movements": results['glint_movements'],
#                 "Liveness Score (%)": results['liveness_score'],
#                 "Decision": results['decision'],
#                 "blink_detected": results['blink_detected'],
#                 "blink_count": results['blink_count'],
#             })

#             self.frame_count += 1
#             self.last_frame_time = time.time()
#             self.save_to_memory()

#             return results
#         except Exception as e:
#             print(f"Error processing frame: {e}")
#             return None

#     def save_results(self):
#         if self.data_rows:
#             df = pd.DataFrame(self.data_rows)
#             df.to_excel(self.excel_file, index=False)
#             self.results = {
#                 "total_frames_processed": self.frame_count,
#                 "output_folder": self.session_dir,
#                 "excel_file": self.excel_file,
#                 "session_timestamp": self.created_at.isoformat(),
#                 "average_fps": round(sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0, 2)
#             }
#             self.save_to_memory()
#             return self.excel_file
#         return None

#     def get_status(self):
#         return {
#             "status": self.status,
#             "created_at": self.created_at.isoformat(),
#             "frame_count": self.frame_count,
#             "is_active": self.is_active,
#             "current_fps": round(self.get_current_fps(), 2)
#         }

#     def cleanup(self):
#         """Clean up session data"""
#         SESSION_STORE.delete(self.session_id)
#         SESSION_STATE_STORE.delete(self.session_id)


# @app.post("/start-session")
# async def start_session():
#     session_id = str(uuid.uuid4())
#     session = RealTimeSession(session_id)
#     return SessionResponse(session_id=session_id, status="active", message="Session started successfully")


# @app.websocket("/ws/process/{session_id}")
# async def process_frame(websocket: WebSocket, session_id: str):
#     await websocket.accept()
#     session = RealTimeSession.load_from_memory(session_id)
#     if not session:
#         await websocket.close(code=4004, reason="Session not found")
#         return

#     try:
#         while session.is_active:
#             data = await websocket.receive_text()
#             if data == "stop":
#                 session.is_active = False
#                 break
#             try:
#                 if "base64," in data:
#                     data = data.split("base64,")[1]
#                 img_data = base64.b64decode(data)
#                 nparr = np.frombuffer(img_data, np.uint8)
#                 frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

#                 if frame is not None:
#                     results = session.process_frame(frame)
#                     if results:
#                         await websocket.send_json({
#                             "frame_number": session.frame_count,
#                             "liveness_score": results['liveness_score'],
#                             "decision": results['decision'],
#                             "blink_detected": results['blink_detected'],
#                             "blink_count": results['blink_count'],
#                             "current_fps": round(session.get_current_fps(), 2)
#                         })
#             except Exception as e:
#                 await websocket.send_json({"error": str(e)})
#     except WebSocketDisconnect:
#         print("WebSocket disconnected")
#     finally:
#         session.save_results()
#         session.status = "completed"
#         session.is_active = False
#         session.cleanup()  # Clean up session data


# # @app.post("/stop-session/{session_id}")
# # async def stop_session(session_id: str):
# #     session = RealTimeSession.load_from_memory(session_id)
# #     if not session:
# #         raise HTTPException(status_code=404, detail="Session not found")
# #     session.is_active = False
# #     session.status = "completed"
# #     session.save_results()
# #     session.cleanup()  # Clean up session data
# #     return {"message": "Session stopped successfully"}
# @app.post("/stop-session/{session_id}")
# async def stop_session(session_id: str, keep: bool = False):
#     session = RealTimeSession.load_from_memory(session_id)
#     if not session:
#         raise HTTPException(status_code=404, detail="Session not found")

#     session.is_active = False
#     session.status = "completed"
#     session.save_results()

#     if not keep:
#         session_dir = os.path.join(REALTIME_DIR, session_id)
#         if os.path.exists(session_dir):
#             shutil.rmtree(session_dir)

#     SESSION_STORE.delete(session_id)
#     SESSION_STATE_STORE.delete(session_id)

#     return {"message": f"Session stopped and files {'retained' if keep else 'deleted'}"}



# @app.get("/session/{session_id}")
# async def get_session_status(session_id: str):
#     session = RealTimeSession.load_from_memory(session_id)
#     if not session:
#         raise HTTPException(status_code=404, detail="Session not found")
#     return JSONResponse(content=session.get_status())


# @app.get("/session/{session_id}/results")
# async def get_session_results(session_id: str):
#     session = RealTimeSession.load_from_memory(session_id)
#     if not session:
#         raise HTTPException(status_code=404, detail="Session not found")
#     if session.status != "completed":
#         raise HTTPException(status_code=400, detail="Processing not completed")
#     if not session.results:
#         session.save_results()
#     return JSONResponse(content=session.results)


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import uuid
from datetime import datetime, timedelta
import os
import cv2
import numpy as np
import base64
import pandas as pd
import pickle
import shutil  # ✅ Added
from glints_movement_hnpb import GlintDetector
from typing import Optional, Dict, Any
import time

app = FastAPI(title="Glints Processing API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Local memory session stores with expiration
class MemoryStore:
    def __init__(self):
        self._store: Dict[str, Any] = {}
        self._expiry: Dict[str, datetime] = {}
        self._default_expiry = timedelta(hours=1)

    def set(self, key: str, value: Any, expiry: Optional[timedelta] = None) -> None:
        self._store[key] = value
        self._expiry[key] = datetime.now() + (expiry or self._default_expiry)

    def get(self, key: str) -> Optional[Any]:
        if key in self._store:
            if datetime.now() > self._expiry[key]:
                self.delete(key)
                return None
            return self._store[key]
        return None

    def delete(self, key: str) -> None:
        self._store.pop(key, None)
        self._expiry.pop(key, None)

    def cleanup(self) -> None:
        now = datetime.now()
        expired_keys = [k for k, v in self._expiry.items() if now > v]
        for key in expired_keys:
            self.delete(key)

# Initialize stores
SESSION_STORE = MemoryStore()
SESSION_STATE_STORE = MemoryStore()

# Session directory
REALTIME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_sessions")
os.makedirs(REALTIME_DIR, exist_ok=True)

# Detector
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
        self.save_to_memory()

    def save_to_memory(self):
        SESSION_STORE.set(self.session_id, self)

    @classmethod
    def load_from_memory(cls, session_id):
        return SESSION_STORE.get(session_id)

    def get_current_fps(self):
        current_time = time.time()
        self.frame_times.append(current_time)
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        if len(self.frame_times) < 2:
            return 0
        time_diffs = [self.frame_times[i] - self.frame_times[i - 1] for i in range(1, len(self.frame_times))]
        avg_time = sum(time_diffs) / len(time_diffs)
        return 1.0 / avg_time if avg_time > 0 else 0

    def process_frame(self, frame):
        try:
            prev_state = SESSION_STATE_STORE.get(self.session_id) or {
                'prev_gray': None,
                'prev_real_glints': None,
                'prev_eye_centers': None,
                'movement_history': None,
                'blink_counter': 0,
                'total_blinks': 0
            }

            results = detector.detect_glints_movement(
                frame,
                prev_gray=prev_state['prev_gray'],
                prev_real_glints=prev_state['prev_real_glints'],
                prev_eye_centers=prev_state['prev_eye_centers'],
                movement_history=prev_state['movement_history'],
                blink_counter=prev_state['blink_counter'],
                total_blinks=prev_state['total_blinks']
            )

            next_state = results['next_state']
            SESSION_STATE_STORE.set(self.session_id, {
                'prev_gray': next_state['prev_gray'],
                'prev_real_glints': next_state['prev_real_glints'],
                'prev_eye_centers': next_state['prev_eye_centers'],
                'movement_history': next_state['movement_history'],
                'blink_counter': next_state['blink_counter'],
                'total_blinks': next_state['total_blinks']
            })

            current_fps = self.get_current_fps()

            frame_filename = os.path.join(self.session_dir, f"frame_{self.frame_count + 1}.jpg")
            cv2.imwrite(frame_filename, results["combined_glints_img"])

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
            self.save_to_memory()

            return results
        except Exception as e:
            print(f"Error processing frame: {e}")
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
            self.save_to_memory()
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
    session_id = str(uuid.uuid4())
    session = RealTimeSession(session_id)
    return SessionResponse(session_id=session_id, status="active", message="Session started successfully")


@app.websocket("/ws/process/{session_id}")
async def process_frame(websocket: WebSocket, session_id: str):
    await websocket.accept()
    session = RealTimeSession.load_from_memory(session_id)
    if not session:
        await websocket.close(code=4004, reason="Session not found")
        return

    try:
        while session.is_active:
            data = await websocket.receive_text()
            if data == "stop":
                session.is_active = False
                break
            try:
                if "base64," in data:
                    data = data.split("base64,")[1]
                img_data = base64.b64decode(data)
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is not None:
                    results = session.process_frame(frame)
                    if results:
                        await websocket.send_json({
                            "frame_number": session.frame_count,
                            "liveness_score": results['liveness_score'],
                            "decision": results['decision'],
                            "blink_detected": results['blink_detected'],
                            "blink_count": results['blink_count'],
                            "current_fps": round(session.get_current_fps(), 2)
                        })
            except Exception as e:
                await websocket.send_json({"error": str(e)})
    except WebSocketDisconnect:
        print("WebSocket disconnected")
    finally:
        session.save_results()
        session.status = "completed"
        session.is_active = False
        # ❌ No session.cleanup() here — wait for /stop-session to clean up


@app.post("/stop-session/{session_id}")
async def stop_session(session_id: str, keep: bool = False):
    session = RealTimeSession.load_from_memory(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    session.is_active = False
    session.status = "completed"
    session.save_results()

    if not keep:
        session_dir = os.path.join(REALTIME_DIR, session_id)
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir)

    SESSION_STORE.delete(session_id)
    SESSION_STATE_STORE.delete(session_id)

    return {"message": f"Session stopped and files {'retained' if keep else 'deleted'}"}


@app.get("/session/{session_id}")
async def get_session_status(session_id: str):
    session = RealTimeSession.load_from_memory(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return JSONResponse(content=session.get_status())


@app.get("/session/{session_id}/results")
async def get_session_results(session_id: str):
    session = RealTimeSession.load_from_memory(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.status != "completed":
        raise HTTPException(status_code=400, detail="Processing not completed")
    if not session.results:
        session.save_results()

    # ✅ Check if file still exists
    if not os.path.exists(session.excel_file):
        raise HTTPException(status_code=410, detail="Excel file no longer available (session files deleted)")

    return JSONResponse(content=session.results)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
