# import cv2
# import base64
# import requests
# import time
# import os
# import websockets
# import asyncio
# import json

# # 📁 Config
# VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 15.31.32.mp4"
# SERVER_URL = "http://localhost:8000"
# WS_URL = "ws://localhost:8000"
# LOCAL_SAVE_DIR = "C:\\Users\\Lenovo\\Project\\downloaded_results"
# os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)

# async def send_video_frames(video_path):
#     # 1. Start session
#     start_resp = requests.post(f"{SERVER_URL}/start-session")
#     start_data = start_resp.json()
#     session_id = start_data['session_id']
#     print(f"[SESSION] Started with ID: {session_id}")

#     # 2. Open video
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print("[ERROR] Could not open video")
#         return

#     # 3. Connect to WebSocket
#     async with websockets.connect(f"{WS_URL}/ws/process/{session_id}") as ws:
#         frame_count = 0
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             # Encode frame as JPEG + base64
#             _, buffer = cv2.imencode('.jpg', frame)
#             jpg_as_text = base64.b64encode(buffer).decode('utf-8')

#             # Send to WebSocket
#             await ws.send(jpg_as_text)

#             # Receive result
#             response = await ws.recv()
#             try:
#                 result = json.loads(response)
#                 print(f"[FRAME {frame_count+1}] Score: {result.get('liveness_score')}% | Blink: {result.get('blink_detected')}")
#             except Exception as e:
#                 print(f"[ERROR] {e} -- raw response: {response}")

#             frame_count += 1
#             time.sleep(0.04)  # Optional: 25 FPS pacing

#         # 4. Send stop
#         await ws.send("stop")
#         print("[INFO] Finished sending frames. Waiting for session finalization...")

#     cap.release()

#     # 5. Get result metadata
#     results_url = f"{SERVER_URL}/session/{session_id}/results"
#     status_url = f"{SERVER_URL}/session/{session_id}"
#     while True:
#         try:
#             res = requests.get(results_url)
#             if res.status_code == 200:
#                 data = res.json()
#                 print(f"[RESULTS] Excel file located at: {data['excel_file']}")
#                 server_excel_path = data['excel_file']
#                 break
#             else:
#                 print("[WAIT] Session still processing...")
#         except Exception as e:
#             print("[ERROR] Waiting for result:", e)
#         time.sleep(1)

#     # 6. Download Excel file from server path
#     # Assuming server exposes file path as static or shared drive
#     # If not, you'll need to add a download endpoint to the server
#     filename = os.path.basename(server_excel_path)
#     new_path = os.path.join(LOCAL_SAVE_DIR, filename)
#     if os.path.exists(server_excel_path):
#         with open(server_excel_path, 'rb') as fsrc, open(new_path, 'wb') as fdst:
#             fdst.write(fsrc.read())
#         print(f"[SAVED] Excel file copied to local: {new_path}")
#     else:
#         print(f"[WARNING] Cannot access Excel file at: {server_excel_path}")

# # 🚀 Run it
# asyncio.run(send_video_frames(VIDEO_PATH))
# import cv2
# import base64
# import requests
# import time
# import os
# import websockets
# import asyncio
# import json

# # Config
# VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 15.31.32.mp4"
# SERVER_URL = "http://localhost:8000"
# WS_URL = "ws://localhost:8000"
# LOCAL_SAVE_DIR = "C:\\Users\\Lenovo\\Project\\downloaded_results"
# os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)


# async def send_video_frames(video_path):
#     # 1. Start session
#     start_resp = requests.post(f"{SERVER_URL}/start-session")
#     start_data = start_resp.json()
#     session_id = start_data['session_id']
#     print(f"[SESSION] Started with ID: {session_id}")

#     # 2. Open video
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print("[ERROR] Could not open video")
#         return

#     # 3. Connect to WebSocket
#     async with websockets.connect(f"{WS_URL}/ws/process/{session_id}") as ws:
#         frame_count = 0
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             # Encode frame as JPEG + base64
#             _, buffer = cv2.imencode('.jpg', frame)
#             jpg_as_text = base64.b64encode(buffer).decode('utf-8')

#             # Send frame
#             await ws.send(jpg_as_text)

#             # Receive per-frame result
#             response = await ws.recv()
#             try:
#                 result = json.loads(response)
#                 print(f"[FRAME {frame_count+1}] Liveness: {result.get('liveness_score')}% | Blink: {result.get('blink_detected')}")
#             except Exception as e:
#                 print(f"[ERROR] {e} -- raw response: {response}")

#             frame_count += 1
#             time.sleep(0.04)  # ~25 FPS pacing

#         # 4. Send stop signal to websocket
#         await ws.send("stop")
#         print("[INFO] Sent stop signal. Waiting for session to finalize...")

#     cap.release()

#     # 5. Poll results endpoint until ready
#     results_url = f"{SERVER_URL}/session/{session_id}/results"
#     while True:
#         res = requests.get(results_url)
#         if res.status_code == 200:
#             data = res.json()
#             print(f"[RESULTS] Session completed. Metadata: {data}")
#             break
#         else:
#             print("[WAIT] Results not ready, retrying in 1 second...")
#             time.sleep(1)

#     # 6. Download Excel file from server path
#     excel_path_on_server = data.get("excel_file")
#     if not excel_path_on_server:
#         print("[ERROR] Excel file path not found in results")
#         return

#     # Try to read the file from the server path (server and client on same machine)
#     filename = os.path.basename(excel_path_on_server)
#     local_save_path = os.path.join(LOCAL_SAVE_DIR, filename)

#     if os.path.exists(excel_path_on_server):
#         with open(excel_path_on_server, "rb") as fsrc, open(local_save_path, "wb") as fdst:
#             fdst.write(fsrc.read())
#         print(f"[SAVED] Excel results saved locally at: {local_save_path}")
#     else:
#         print(f"[WARNING] Cannot access Excel file on server at: {excel_path_on_server}")

#     # 7. Call stop-session endpoint to stop and cleanup
#     stop_resp = requests.post(f"{SERVER_URL}/stop-session/{session_id}")
#     if stop_resp.status_code == 200:
#         print(f"[STOP] Session {session_id} stopped and cleaned up successfully.")
#     else:
#         print(f"[ERROR] Failed to stop session {session_id}: HTTP {stop_resp.status_code}")


# if __name__ == "__main__":
#     asyncio.run(send_video_frames(VIDEO_PATH))
import cv2
import base64
import requests
import time
import os
import websockets
import asyncio
import json

# Configuration
VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 15.31.32.mp4"
SERVER_URL = "http://localhost:8000"
WS_URL = "ws://localhost:8000"
LOCAL_SAVE_DIR = "C:\\Users\\Lenovo\\Project\\downloaded_results"
os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)


async def send_video_frames(video_path):
    # 1. Start session
    print("[STEP 1] Starting session...")
    try:
        start_resp = requests.post(f"{SERVER_URL}/start-session")
        start_resp.raise_for_status()
        start_data = start_resp.json()
        session_id = start_data['session_id']
        print(f"[SESSION] Started with ID: {session_id}")
    except Exception as e:
        print(f"[ERROR] Failed to start session: {e}")
        return

    # 2. Open video
    print("[STEP 2] Opening video...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[ERROR] Could not open video file")
        return

    # 3. Connect and send frames
    print("[STEP 3] Sending frames over WebSocket...")
    try:
        async with websockets.connect(f"{WS_URL}/ws/process/{session_id}") as ws:
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break  # End of video

                # Encode frame to base64
                _, buffer = cv2.imencode('.jpg', frame)
                jpg_as_text = base64.b64encode(buffer).decode('utf-8')

                # Send frame
                await ws.send(jpg_as_text)

                # Receive and print result
                response = await ws.recv()
                try:
                    result = json.loads(response)
                    print(f"[FRAME {frame_count+1}] Liveness: {result.get('liveness_score')}% | Blink: {result.get('blink_detected')} | FPS: {result.get('current_fps')}")
                except json.JSONDecodeError:
                    print(f"[WARN] Non-JSON response: {response}")

                frame_count += 1
                time.sleep(0.04)  # Simulate 25 FPS

            # 4. Stop the session on server
            print("[STEP 4] Sending 'stop' signal...")
            await ws.send("stop")

            # Wait for closure or status confirmation
            try:
                while True:
                    msg = await ws.recv()
                    try:
                        data = json.loads(msg)
                        if data.get("status") == "completed":
                            print("[INFO] Session processing complete.")
                            break
                    except Exception:
                        pass
            except websockets.exceptions.ConnectionClosedOK:
                print("[INFO] WebSocket closed by server.")
    except Exception as e:
        print(f"[ERROR] WebSocket error: {e}")
    finally:
        cap.release()

    # 5. Poll results
    print("[STEP 5] Polling results...")
    results_url = f"{SERVER_URL}/session/{session_id}/results"
    server_excel_path = None
    while True:
        try:
            res = requests.get(results_url)
            if res.status_code == 200:
                data = res.json()
                server_excel_path = data['excel_file']
                print(f"[RESULTS] Found Excel at: {server_excel_path}")
                break
            else:
                print("[WAIT] Results not ready, retrying...")
        except Exception as e:
            print(f"[ERROR] Polling failed: {e}")
        time.sleep(1)

    # 6. Copy Excel file locally
    print("[STEP 6] Copying result locally...")
    try:
        if server_excel_path and os.path.exists(server_excel_path):
            filename = os.path.basename(server_excel_path)
            new_path = os.path.join(LOCAL_SAVE_DIR, filename)
            with open(server_excel_path, 'rb') as fsrc, open(new_path, 'wb') as fdst:
                fdst.write(fsrc.read())
            print(f"[SAVED] Excel file saved at: {new_path}")
        else:
            print(f"[WARNING] Cannot access result file at: {server_excel_path}")
    except Exception as e:
        print(f"[ERROR] Copying file failed: {e}")

    # 7. Explicitly stop session
    print("[STEP 7] Stopping session...")
    try:
        stop_resp = requests.post(f"{SERVER_URL}/stop-session/{session_id}")
        if stop_resp.status_code == 200:
            print(f"[INFO] Session {session_id} stopped successfully.")
        else:
            print(f"[WARNING] Could not stop session (maybe already stopped).")
    except Exception as e:
        print(f"[ERROR] Stop request failed: {e}")


# Run
if __name__ == "__main__":
    asyncio.run(send_video_frames(VIDEO_PATH))
