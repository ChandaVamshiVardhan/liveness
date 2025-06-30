import asyncio
import websockets
import requests
import base64
import cv2
import time
import json
import os
from datetime import datetime
from pathlib import Path

# Configuration
VIDEO_PATH = "C:\\Users\\Vamshi Vardhan\\Album 1\\person10.mp4"
# VIDEO_PATH = "C:\\Users\\Admin\\New folder (2)\\WhatsApp Video 2025-05-26 at 15.31.32.mp4"
# SERVER_URL = "http://biosdk.credissuer.com:8001"  # Change this if using remote server
# WS_URL = "ws://biosdk.credissuer.com:8001"  # Change this if using remote server
SERVER_URL = "http://localhost:8000"  # Change this if using remote server
WS_URL = "ws://localhost:8000"  # Change this if using remote server
LOCAL_SAVE_DIR = Path("C:\\Users\\Vamshi Vardhan\\r2")

# Ensure save directory exists
LOCAL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

async def send_video_frames(video_path):
    session_id = None
    cap = None
    
    try:
        print("[STEP 1] Starting session...")
        try:
            resp = requests.post(f"{SERVER_URL}/start-session")
            resp.raise_for_status()
            session_id = resp.json()['session_id']
            print(f"[SESSION] Started with ID: {session_id}")
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Could not start session: {e}")
            return

        print("[STEP 2] Opening video...")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video file: {video_path}")
            return        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_delay = 1.0 / fps if fps > 0 else 0
        print(f"[INFO] Video FPS: {fps:.2f}")

        print("[STEP 3] Connecting to WebSocket...")
        ws_endpoint = f"{WS_URL}/ws/process/{session_id}"
        print(f"[DEBUG] Connecting to WebSocket at: {ws_endpoint}")
        try:
            async with websockets.connect(ws_endpoint, ping_interval=None) as ws:
                frame_count = 0
                start_time = time.time()
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Encode frame
                    _, buffer = cv2.imencode('.jpg', frame)
                    jpg_as_text = base64.b64encode(buffer).decode('utf-8')

                    # Send frame
                    await ws.send(jpg_as_text)

                    # Receive and process response with timeout
                    try:
                        response = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        result = json.loads(response)
                        if 'error' in result:
                            print(f"[SKIP] Backend error for frame {frame_count + 1}: {result['error']}")
                            frame_count += 1
                            continue
                        print(f"[FRAME {frame_count + 1}] Liveness: {result.get('liveness_score')}% | "
                              f"Blink: {result.get('blink_detected')} | FPS: {result.get('current_fps')}")
                    except asyncio.TimeoutError:
                        print(f"[TIMEOUT] No response for frame {frame_count + 1}, skipping.")
                        frame_count += 1
                        continue
                    except json.JSONDecodeError:
                        print(f"[WARN] Non-JSON response: {response}")
                    except Exception as e:
                        print(f"[ERROR] Processing response: {e}")

                    frame_count += 1
                    
                    # Calculate sleep time to maintain video's native frame rate
                    elapsed = time.time() - start_time
                    target_time = frame_count * frame_delay
                    if elapsed < target_time:
                        await asyncio.sleep(target_time - elapsed)

                print("[STEP 4] Sending stop signal...")
                await ws.send("stop")
                print("[DEBUG] Stop signal sent, waiting for completion message...")

                # Wait for completion confirmation
                try:
                    while True:
                        print("[DEBUG] Waiting for completion message...")
                        msg = await ws.recv()
                        print(f"[DEBUG] Received message: {msg}")
                        data = json.loads(msg)
                        if data.get("status") == "completed":
                            print("[INFO] Session processing complete.")
                            break
                except websockets.exceptions.ConnectionClosed:
                    print("[INFO] WebSocket connection closed.")
                except Exception as e:
                    print(f"[WARN] Error waiting for completion: {e}")
                print("[DEBUG] Exited completion wait loop")

        except websockets.exceptions.WebSocketException as e:
            print(f"[ERROR] WebSocket error: {e}")
        except Exception as e:
            print(f"[ERROR] Unexpected error during WebSocket communication: {e}")
        print("[DEBUG] Exited WebSocket context")

        
        print("[STEP 5] Polling for results...")
        results_url = f"{SERVER_URL}/session/{session_id}/results"
        max_retries = 10
        retry_count = 0

        while retry_count < max_retries:
            try:
                print(f"[DEBUG] Polling attempt {retry_count + 1}/{max_retries}")
                res = requests.get(results_url)
                if res.status_code == 200:
                    result_json = res.json()
                    video_name = Path(video_path).stem.replace(" ", "_")
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    prefix = f"{video_name}_{timestamp}"

                    # Download Excel files
                    for label, url_key in [("glints", "glints_excel_url"), ("otus", "otus_excel_url")]:
                        file_url = f"{SERVER_URL}{result_json.get(url_key, '')}"
                        if file_url:
                            file_name = f"{prefix}_{label}_results_{timestamp}.xlsx"
                            try:
                                excel_resp = requests.get(file_url)
                                if excel_resp.status_code == 200:
                                    with open(LOCAL_SAVE_DIR / file_name, 'wb') as f:
                                        f.write(excel_resp.content)
                                    print(f"[SAVED] {label.upper()} Excel saved: {file_name}")
                                else:
                                    print(f"[WARN] Failed to download {label} Excel ({excel_resp.status_code})")
                            except Exception as e:
                                print(f"[ERROR] Error downloading {label} Excel: {e}")
                    
                    # Get frame zip URLs
                    zip_response = requests.get(f"{SERVER_URL}/session/{session_id}/frames")
                    if zip_response.status_code == 200:
                        zip_json = zip_response.json()
                        for label, url_key in [("glints", "glints_frames_zip_url"), ("otus", "otus_frames_zip_url")]:
                            zip_url = f"{SERVER_URL}{zip_json.get(url_key, '')}"
                            zip_name = f"{prefix}_{label}_frames_{timestamp}.zip"
                            try:
                                r = requests.get(zip_url)
                                if r.status_code == 200:
                                    with open(LOCAL_SAVE_DIR / zip_name, 'wb') as f:
                                        f.write(r.content)
                                    print(f"[SAVED] {label.upper()} frames ZIP saved: {zip_name}")
                                else:
                                    print(f"[WARN] Failed to download {label} ZIP ({r.status_code})")
                            except Exception as e:
                                print(f"[ERROR] Error downloading {label} ZIP: {e}")
                        try:
                            scores = {
                                "movement_score": float(result_json.get("movement_score", 0)),
                                "glints_ratio_score": float(result_json.get("glints_ratio_score", 0)),
                                "otus_mean_glints_score": float(result_json.get("otus_mean_glints_score", 0)),
                                "total_score": float(result_json.get("total_score", 0)),
                                "passed_threshold": bool(result_json.get("passed_threshold", False)),
                                "threshold_value": float(result_json.get("threshold_value", 43.55)),
                            }

                            import pandas as pd
                            df_scores = pd.DataFrame([scores])
                            scores_excel = LOCAL_SAVE_DIR / f"{prefix}_scores.xlsx"
                            df_scores.to_excel(scores_excel, index=False)
                            print(f"[SAVED] Scores saved as Excel: {scores_excel.name}")
                        except Exception as e:
                            print(f"[ERROR] Failed to save scores for {video_name}: {e}")
        
                    break
                
                else:
                    print(f"[WAIT] Results not ready (status {res.status_code}), retrying...")
            except Exception as e:
                print(f"[ERROR] Polling error: {e}")

            retry_count += 1
            await asyncio.sleep(2)

        if retry_count >= max_retries:
            print("[ERROR] Timed out waiting for results")

        print("[STEP 7] Stopping session...")
        try:
            print(f"[DEBUG] Calling stop-session endpoint for session {session_id}")
            stop_resp = requests.post(f"{SERVER_URL}/stop-session/{session_id}")
            if stop_resp.status_code == 200:
                print("[INFO] Session stopped successfully.")
            else:
                print(f"[WARN] Could not stop session (status {stop_resp.status_code})")
        except Exception as e:
            print(f"[ERROR] Stopping session failed: {e}")
        print("[DEBUG] Cleanup complete")

    except Exception as e:
        print(f"[ERROR] Fatal error in send_video_frames: {e}")
    finally:
        if cap is not None:
            cap.release()

# if __name__ == "__main__":
#     try:
#         asyncio.run(send_video_frames(VIDEO_PATH))
#     except KeyboardInterrupt:
#         print("\n[INFO] Script interrupted by user")
#     except Exception as e:
#         print(f"[ERROR] Fatal error: {e}")

if __name__ == "__main__":
    VIDEO_FOLDER = Path("C:\\Users\\Vamshi Vardhan\\Searches")
    SUPPORTED_FORMATS = [".mp4", ".avi", ".mov", ".mkv"]

    try:
        video_files = sorted([f for f in VIDEO_FOLDER.glob("*") if f.suffix.lower() in SUPPORTED_FORMATS])

        if not video_files:
            print(f"[INFO] No video files found in: {VIDEO_FOLDER}")
        else:
            print(f"[INFO] Found {len(video_files)} video(s) to process.")
            for idx, video_path in enumerate(video_files, 1):
                print(f"\n[PROCESSING {idx}/{len(video_files)}] File: {video_path.name}")
                try:
                    asyncio.run(send_video_frames(str(video_path)))
                except Exception as e:
                    print(f"[ERROR] Failed processing {video_path.name}: {e}")
    except KeyboardInterrupt:
        print("\n[INFO] Batch processing interrupted by user.")
