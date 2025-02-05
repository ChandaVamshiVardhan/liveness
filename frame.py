import cv2
from flask import Flask, Response, jsonify
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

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

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/check_liveness')
def check_liveness():
    # This is a simple placeholder - you would implement actual liveness detection here
    return jsonify({"status": "success", "message": "Liveness check complete"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)