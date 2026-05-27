from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import threading
import time
import os
import json
import base64
from db_manager import init_db, insert_record, get_recent_records, get_summary_stats
from yolo_detector import YoloDetector
from hardware_control import HardwareController

app = Flask(__name__)

# Initialize subsystems
init_db()
detector = YoloDetector()
hardware = HardwareController()

# Camera instance (shared thread-safe)
camera = None
camera_lock = threading.Lock()

# Mapping from YOLO classes to nominal dimensions (mm) for DB recording
NOMINAL_SIZES = {
    'M3': 3.0,
    'M4': 4.0,
    'M5': 5.0,
    'M6': 6.0
}

def get_camera():
    global camera
    with camera_lock:
        if camera is None:
            # Open USB Webcam (typically index 0)
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                print("Warning: Could not open USB Webcam. A simulated camera feed will be used.")
        return camera

def generate_video_stream():
    """Generates a live video stream from the webcam."""
    cap = get_camera()
    while True:
        if cap is not None and cap.isOpened():
            success, frame = cap.read()
            if not success:
                # Fallback to simulated feed if camera read fails
                frame = create_simulated_frame()
        else:
            frame = create_simulated_frame()
            time.sleep(0.05)
            
        # Encode as JPEG
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

def create_simulated_frame():
    """Creates a gray test screen when no physical camera is found."""
    img = np.zeros((480, 640, 3), dtype=np.uint8) + 200
    cv2.putText(img, "SIMULATED FEED (No USB Camera)", (80, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)
    return img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Route that returns the live MJPEG stream."""
    return Response(generate_video_stream(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/inspect', methods=['POST'])
def inspect():
    """Performs the full quality inspection sequence using YOLOv8n."""
    cap = get_camera()
    frame = None
    
    # 1. Capture image
    if cap is not None and cap.isOpened():
        # Flush buffer to get latest frame
        for _ in range(5):
            cap.grab()
        success, frame = cap.read()
        
    if frame is None:
        # If camera not working, generate a mock sample for testing
        print("Using simulated sample image for inspection.")
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
        
        # Check if we should inject a scratch for testing
        req_data = request.get_json(silent=True) or {}
        if req_data.get('mock_scratch'):
            os.environ['MOCK_SCRATCH'] = '1'
        else:
            os.environ['MOCK_SCRATCH'] = '0'
            
    # Save a copy of the raw capture
    raw_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latest_capture.jpg')
    cv2.imwrite(raw_path, frame)
    
    # 2. Run Single YOLOv8n Inference for both scratches and holes
    detect_res = detector.detect(frame)
    
    scratch_detected = detect_res['scratch_detected']
    holes = detect_res['holes']
    final_annotated_img = detect_res['annotated_image']
    
    status = "PASS"
    fail_reason = None
    hole_count = len(holes)
    hole_sizes = []
    classifications = []
    
    # Extract hole classifications and map to nominal sizes
    for h in holes:
        cls_name = h['class_name']
        classifications.append(cls_name)
        # Record nominal mm size based on classification label
        hole_sizes.append(NOMINAL_SIZES.get(cls_name, 0.0))
        
    if scratch_detected:
        status = "FAIL"
        fail_reason = "Scratch defect detected"
    elif hole_count == 0:
        status = "FAIL"
        fail_reason = "No holes detected (expected pattern not found)"
    else:
        # Verify that all classified holes are valid (M3-M6)
        invalid_holes = [c for c in classifications if c not in NOMINAL_SIZES]
        if len(invalid_holes) > 0:
            status = "FAIL"
            fail_reason = f"Detected non-standard/invalid hole types: {invalid_holes}"
            
    # 3. Trigger Hardware GPIO Signals
    # Trigger non-blocking to prevent UI delay
    if status == "PASS":
        threading.Thread(target=hardware.signal_pass).start()
    else:
        threading.Thread(target=hardware.signal_fail).start()
        
    # 4. Save Inspection Result to SQLite
    insert_record(
        status=status,
        scratch_detected=scratch_detected,
        hole_count=hole_count,
        hole_sizes=hole_sizes,
        classification=classifications,
        fail_reason=fail_reason
    )
    
    # 5. Encode result image for web UI display
    _, buffer = cv2.imencode('.jpg', final_annotated_img)
    encoded_image = base64.b64encode(buffer).decode('utf-8')
    
    # 6. Get updated stats
    stats = get_summary_stats()
    
    # Create boxes representation for front-end details table if needed
    response = {
        'status': status,
        'scratch_detected': scratch_detected,
        'hole_count': hole_count,
        'hole_sizes': hole_sizes,
        'classifications': classifications,
        'fail_reason': fail_reason,
        'image': f"data:image/jpeg;base64,{encoded_image}",
        'stats': stats,
        # Include detailed coordinates for visual feedback on UI
        'holes_details': [
            {'name': h['class_name'], 'box': h['box'], 'confidence': round(h['confidence'], 2)}
            for h in holes
        ]
    }
    
    return jsonify(response)

@app.route('/history', methods=['GET'])
def history():
    records = get_recent_records(15)
    return jsonify(records)

@app.route('/stats', methods=['GET'])
def stats():
    return jsonify(get_summary_stats())

if __name__ == '__main__':
    # On PYNQ-Z2, we run on port 5000 (accessible on local network)
    # Allow connection from external devices (host=0.0.0.0)
    app.run(host='0.0.0.0', port=5000, debug=False)
