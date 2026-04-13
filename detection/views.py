import os
import uuid
import cv2
import av
import numpy as np
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from ultralytics import YOLO

# --- Configuration & Global Model Load ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
model = YOLO(MODEL_PATH)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "static", "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --- Parameters ---
FOCAL_LENGTH_PX = 700 
# 0.25 captures the center 50% of the screen (Left/Right angles included)
SAME_LANE_RATIO = 0.25  
NEAR_THRESHOLD = 25.0   # Meters

REAL_HEIGHTS = {
    "car": 1.5, "pedestrian": 1.7, "cyclist": 1.7, 
    "truck": 3.5, "bus": 3.0, "van": 2.0
}
DEFAULT_HEIGHT = 1.5

# --- Helper Logic ---

def get_real_height(class_name):
    return REAL_HEIGHTS.get(class_name.lower(), DEFAULT_HEIGHT)

def estimate_distance(real_h, focal_px, box_h_px):
    if box_h_px < 1: return None
    return round((real_h * focal_px) / box_h_px, 1)

def run_detection(input_path, output_path, conf_threshold):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    focal = FOCAL_LENGTH_PX * (w / 1280)
    
    # Initialize PyAV for Browser-compatible MP4
    output_container = av.open(output_path, mode="w")
    stream = output_container.add_stream("h264", rate=int(fps))
    stream.width, stream.height = w, h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "fast"}
    
    frame_count = 0
    total_detections = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        results = model(frame, conf=conf_threshold)[0]
        annotated = frame.copy() 
        
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_h = y2 - y1
            cls_name = model.names[int(box.cls[0])]
            
            # 1. Distance Calculation
            dist = estimate_distance(get_real_height(cls_name), focal, box_h)
            
            # 2. Wide Lane Logic (Includes slight angles)
            cx = (x1 + x2) / 2
            center_offset = abs((cx / w) - 0.5)
            is_in_view = center_offset < SAME_LANE_RATIO

            # --- FILTER: Only draw if within Wide Lane Corridor AND Distance < 25m ---
            if dist and is_in_view and dist < NEAR_THRESHOLD:
                total_detections += 1
                
                # Draw the Red Box (Size matches object)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                
                # Labeling
                label = f"{cls_name.upper()} {dist}m"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Position Label Background
                lx, ly = x1, y1 - 10
                if ly < 25: ly = y1 + th + 10 # Flip if object is at top edge
                
                # Draw Red Background + White Text
                cv2.rectangle(annotated, (lx, ly - th - 5), (lx + tw, ly + 5), (0, 0, 255), -1)
                cv2.putText(annotated, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Encode Frame to Video
        rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        av_frame = av.VideoFrame.from_ndarray(rgb_frame, format="rgb24")
        for packet in stream.encode(av_frame):
            output_container.mux(packet)
        
        frame_count += 1

    # Flush and Close
    for packet in stream.encode(None):
        output_container.mux(packet)
    
    cap.release()
    output_container.close()
    return frame_count, total_detections

# --- Django Views ---

def index(request):
    return render(request, 'index.html')

@csrf_exempt
@require_http_methods(["POST"])
def detect(request):
    if 'video' not in request.FILES:
        return JsonResponse({"error": "No video file"}, status=400)
    
    video_file = request.FILES['video']
    conf = float(request.POST.get('confidence', 0.4))
    
    uid = uuid.uuid4().hex
    ext = video_file.name.split('.')[-1]
    input_path = os.path.join(UPLOAD_FOLDER, f"{uid}_in.{ext}")
    output_name = f"{uid}_out.mp4"
    output_path = os.path.join(OUTPUT_FOLDER, output_name)
    
    # Save Uploaded File
    with open(input_path, 'wb+') as f:
        for chunk in video_file.chunks():
            f.write(chunk)
            
    try:
        frames, detections = run_detection(input_path, output_path, conf)
        if os.path.exists(input_path): os.remove(input_path)
        
        return JsonResponse({
            "output_url": f"/static/outputs/{output_name}",
            "frames_processed": frames,
            "total_detections": detections
        })
    except Exception as e:
        if os.path.exists(input_path): os.remove(input_path)
        return JsonResponse({"error": str(e)}, status=500)