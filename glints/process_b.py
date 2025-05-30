# import cv2
# import os
# import numpy as np
# from datetime import datetime
# import pandas as pd
# from glints_movement_hnpb import detect_glints_movement 
# # from glint_detection_movement import detect_glints_movement  # Import your custom function

# # 📌 Input video file path
# VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 11.24.57.mp4"
# # VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 15.31.32.mp4"
# # 📁 Output folder setup
# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# OUTPUT_FOLDER = f"C:\\Users\\Lenovo\\Project\\GlintDetection\\210_bno_prediction_25_head_inside_avg_glint_real_results_test_{timestamp}"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # 📄 Excel results file setup

# excel_file = os.path.join(OUTPUT_FOLDER, f"results_{timestamp}.xlsx")

# # 🎥 Open video file
# cap = cv2.VideoCapture(VIDEO_PATH)

# if not cap.isOpened():
#     print("[ERROR] Unable to open video file!")
#     exit()

# # 🎬 Get video FPS and length
# TARGET_FPS = 25  # Change this to whatever value you want

# # 🎬 Get video FPS and length
# video_fps = cap.get(cv2.CAP_PROP_FPS)
# total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
# video_length_seconds = total_frames / video_fps

# # ⏱ Frame processing interval in seconds
# interval = 1.0 / TARGET_FPS
# frames_to_process = int(video_length_seconds * TARGET_FPS)
# frame_count = 0
# data_rows = []  # List to store each frame's results as a row

# # 🔁 Process frames
# for i in range(frames_to_process):
#     frame_time = i * interval
#     cap.set(cv2.CAP_PROP_POS_MSEC, frame_time * 1000)
#     ret, frame = cap.read()
#     if not ret:
#         print("[ERROR] Could not read frame!")
#         break

#     print(f"[INFO] Processing Frame {frame_count + 1} at {frame_time:.2f} seconds...")

#     # 🧠 Glint detection
#     results = detect_glints_movement(frame)

#     # 🖼 Save frame image
#     frame_filename = os.path.join(OUTPUT_FOLDER, f"frame_{frame_count + 1}.jpg")
#     cv2.imwrite(frame_filename, results["combined_glints_img"])

#     # 📊 Store frame data
#     data_rows.append({
#         "Frame": frame_count + 1,
#         "Timestamp (sec)": round(frame_time, 2),
#         "Faces Found": results['faces_found'],
#         "Glints Detected": results['glints_detected'],
#         "Real Glints": results['real_glints_count'],
#         "Fake Glints": results['fake_glints_count'],
#         "Glint Movements": results['glint_movements'],
#         "Liveness Score (%)": results['liveness_score'],
#         "Decision": results['decision'],
#         "blink_detected": results['blink_detected'],
#         "blink_count": results['blink_count'],
#     })

#     frame_count += 1

# # 📁 Write to Excel
# df = pd.DataFrame(data_rows)
# df.to_excel(excel_file, index=False)

# # 🔚 Cleanup
# cap.release()
# print(f"[DONE] Processed {frame_count} frames.")
# print(f"[INFO] Results saved in Excel: '{excel_file}'")


import cv2
import os
import numpy as np
from datetime import datetime
import pandas as pd
from glints_movement_hnpb import detect_glints_movement  # Your GlintDetector interface

# 📌 Input video path
VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 11.24.57.mp4"
 # VIDEO_PATH = "C:\\Users\\Lenovo\\Downloads\\WhatsApp Video 2025-05-26 at 15.31.32.mp4"
# 📁 Output directory setup
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FOLDER =  f"C:\\Users\\Lenovo\\Project\\GlintDetection\\20_bno_prediction_25_head_inside_avg_glint_real_results_test_{timestamp}"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 📄 Excel results path
excel_file = os.path.join(OUTPUT_FOLDER, f"results_{timestamp}.xlsx")

# 🎥 Open the video file
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("[ERROR] Unable to open video file!")
    exit()

# 🎯 FPS setup
TARGET_FPS = 25
video_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_length_seconds = total_frames / video_fps

interval = 1.0 / TARGET_FPS
frames_to_process = int(video_length_seconds * TARGET_FPS)

print(f"[INFO] Target FPS: {TARGET_FPS}, Total frames to process: {frames_to_process}")

# 🧠 Initial state
prev_gray = None
prev_real_glints = None
prev_eye_centers = None
movement_history = []
blink_counter = 0
total_blinks = 0

# 📊 Results storage
data_rows = []
frame_count = 0

# 🔁 Process loop
for i in range(frames_to_process):
    frame_time = i * interval
    cap.set(cv2.CAP_PROP_POS_MSEC, frame_time * 1000)
    ret, frame = cap.read()

    if not ret:
        print(f"[WARNING] Frame {i+1} could not be read, skipping...")
        continue

    print(f"[PROCESSING] Frame {frame_count + 1} at {frame_time:.2f} sec")

    results = detect_glints_movement(
        frame,
        prev_gray=prev_gray,
        prev_real_glints=prev_real_glints,
        prev_eye_centers=prev_eye_centers,
        movement_history=movement_history,
        blink_counter=blink_counter,
        total_blinks=total_blinks
    )

    # Update state for next frame
    next_state = results['next_state']
    prev_gray = next_state['prev_gray']
    prev_real_glints = next_state['prev_real_glints']
    prev_eye_centers = next_state['prev_eye_centers']
    movement_history = next_state['movement_history']
    blink_counter = next_state['blink_counter']
    total_blinks = next_state['total_blinks']

    # Save frame with overlay
    frame_filename = os.path.join(OUTPUT_FOLDER, f"frame_{frame_count + 1}.jpg")
    cv2.imwrite(frame_filename, results["combined_glints_img"])

    # Store row
    data_rows.append({
        "Frame": frame_count + 1,
        "Timestamp (sec)": round(frame_time, 2),
        "Faces Found": results['faces_found'],
        "Glints Detected": results['glints_detected'],
        "Real Glints": results['real_glints_count'],
        "Fake Glints": results['fake_glints_count'],
        "Glint Movements": results['glint_movements'],
        "Liveness Score (%)": results['liveness_score'],
        "Decision": results['decision'],
        "Blink Detected": results['blink_detected'],
        "Blink Count": results['blink_count'],
    })

    frame_count += 1

# 📝 Save Excel results
df = pd.DataFrame(data_rows)
df.to_excel(excel_file, index=False)

# 🧹 Cleanup
cap.release()
print(f"\n✅ [DONE] Processed {frame_count} frames.")
print(f"📄 Excel results saved at: {excel_file}")
print(f"🖼️  Frame outputs saved in: {OUTPUT_FOLDER}")
