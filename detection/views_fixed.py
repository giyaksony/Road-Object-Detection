from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import os
import uuid
from ultralytics import YOLO
import cv2
import av
import numpy as np

# Global model load (like Flask)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
model = YOLO(MODEL_PATH)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "static", "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Ported helpers from app.py
FOCAL_LENGTH_PX = 700
REAL_HEIGHTS = {
    "car": 1.5, "van": 2.0, "truck": 3.5, "pedestrian": 1.7,
    "person": 1.7, "cyclist": 1.7, "tram": 3.2, "misc": 1.5, "dontcare": 1.5,
}
DEFAULT_HEIGHT = 1.5
SAME_LANE_RATIO = 0.35  # ±35% from image center for "same lane"

def get_real_height(class_name):
    return REAL_HEIGHTS.get(class_name.lower(), DEFAULT_HEIGHT)

def estimate_distance(real_height_m, focal_px, box_height_px):
    if box_height_px < 1: return None
    return round((real_height_m * focal_px) / box_height_px, 1)

def distance_color(dist):
    if dist < 10: return (0, 0, 255)
    elif dist < 25: return (0, 165, 255)
    elif dist < 50: return (0, 255, 255)
    else: return (0, 255, 0)

def run_detection(input_path, output_path, conf=0.4):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    focal = FOCAL_LENGTH_PX * (w / 1280)
    
    total_detections = 0
    frame_count = 0
    
    output_container = av.open(output_path, mode="w")
    stream = output_container.add_stream("h264", rate=int(fps))
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "fast"}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        results = model(frame, conf=conf)[0]
        annotated = results.plot()
        
        # Lane-aware labels
        same_lane_count = 0
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_h = y2 - y1
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            real_h = get_real_height(cls_name)
            dist = estimate_distance(real_h, focal, box_h)
            
            cx = x1 + (x2 - x1) // 2
            center_ratio = cx / w
            
            if dist and abs(center_ratio - 0.5) < SAME_LANE_RATIO and dist < 25:
                # Near same-lane: class + distance + red box
                label = f"{cls_name} {dist:.1f}m"
                color = distance_color(dist)
                cv2.rectangle(annotated, (x1, y1, x2, y2), (0, 0, 255), 3)  # Red bbox object-sized
                same_lane_count += 1
            else:
                # Far lane: grey FAR only
                label = "FAR"
                color = (128, 128, 128)
            
            # Draw label background + text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            tx = cx - tw // 2
            ty = y2 + th + 8
            if ty + 4 > h: ty = y1 - 8
            
            cv2.rectangle(annotated, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), color, -1)
            cv2.putText(annotated, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        
        # Legend
        legend_y = 20
        legend = [("DANGER", (0,0,255)), ("CAUTION", (0,165,255)), ("SAFE", (0,255,0)), ("FAR", (128,128,128))]
        for txt, col in legend:
            cv2.rectangle(annotated, (10, legend_y-12), (24, legend_y+2), col, -1)
            cv2.putText(annotated, txt, (30, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
            legend_y += 22
        
        total_detections += same_lane_count
        frame_count += 1
        
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        av_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        av_frame = av_frame.reformat(format="yuv420p")
        for packet in stream.encode(av_frame):
            output_container.mux(packet)
    
    for packet in stream.encode(None):
        output_container.mux(packet)
    
    cap.release()
    output_container.close()
    return frame_count, total_detections

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in {"mp4", "avi", "mov", "mkv"}

@csrf_exempt
@require_http_methods(["POST"])
def detect(request):
    if 'video' not in request.FILES:
        return JsonResponse({"error": "No video file"}, status=400)
    
    video_file = request.FILES['video']
    conf = float(request.POST.get('confidence', 0.4))
    
    if video_file.name == "":
        return JsonResponse({"error": "No file selected"}, status=400)
    
    if not allowed_file(video_file.name):
        return JsonResponse({"error": "Unsupported format (mp4/avi/mov/mkv)"}, status=400)
    
    uid = uuid.uuid4().hex
    ext = video_file.name.rsplit(".", 1)[1].lower()
    input_name = f"{uid}_input.{ext}"
    output_name = f"{uid}_output.mp4"
    input_path = os.path.join(UPLOAD_FOLDER, input_name)
    output_path = os.path.join(OUTPUT_FOLDER, output_name)
    
    with open(input_path, 'wb+') as dest:
        for chunk in video_file.chunks():
            dest.write(chunk)
    
    try:
        frames, detections = run_detection(input_path, output_path, conf)
        os.remove(input_path)  # Cleanup
    except Exception as e:
        os.remove(input_path)
        return JsonResponse({"error": str(e)}, status=500)
    
    return JsonResponse({
        "output_url": f"/static/outputs/{output_name}",
        "frames_processed": frames,
        "total_detections": detections
    })

def index(request):
    return render(request, 'index.html')
