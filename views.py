import base64
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.base import ContentFile
from .models import Detection

from roboflow import Roboflow

# Global variables to prevent lagging
last_predictions = []
last_api_call_time = 0
frame_count = 0

# -------------------------------
# LOAD MODEL (ONCE)
# -------------------------------
rf = Roboflow(api_key="4n6KwpOBd9oA8oxiuML3")
project = rf.workspace().project("vehicle-resnet")
model = project.version(1).model

# 🔥 NEW MODEL (LIVE CAMERA ONLY)
rf_live = Roboflow(api_key="4n6KwpOBd9oA8oxiuML3")
project_live = rf_live.workspace("aravind-lpsys").project("vehicle-object-detection-if8ma")
live_model = project_live.version(2).model


# -------------------------------
# HOME
# -------------------------------
def home(request):
    if request.session.get('user_id'):
        return render(request, 'home_loggedin.html', {
            'username': request.session.get('username')
        })
    return render(request, 'home_public.html')


# -------------------------------
# CAMERA PAGE
# -------------------------------
def camera_page(request):
    if not request.session.get('user_id'):
        return redirect('login')
    return render(request, 'camera.html')


# -------------------------------
# CAPTURE + DETECT (FULL FIXED)
# -------------------------------
def capture_image(request):
    if not request.session.get('user_id'):
        return redirect('login')

    if request.method == 'POST':
        image_data = request.POST.get('image')

        # 🔍 DEBUG
        if image_data:
            print("IMAGE RECEIVED OK")
        else:
            print("NO IMAGE RECEIVED")

        if not image_data:
            messages.error(request, "No image captured")
            return redirect('camera_page')

        try:
            # 🔥 Convert base64 → file
            format, imgstr = image_data.split(';base64,')
            ext = format.split('/')[-1]

            file = ContentFile(
                base64.b64decode(imgstr),
                name='capture.' + ext
            )

            # Save to DB
            detection = Detection.objects.create(
                user_id=request.session['user_id'],
                username=request.session['username'],
                image=file
            )

            image_path = detection.image.path

            # 🔥 PREDICT
            result = model.predict(image_path).json()

            print("MODEL RESULT:", result)

            # -------------------------------
            # 🔥 PARSE RESULT CORRECTLY
            # -------------------------------
            predictions = []

            try:
                main_pred = result["predictions"][0]

                # Case: nested predictions
                if "predictions" in main_pred and len(main_pred["predictions"]) > 0:
                    for p in main_pred["predictions"]:
                        conf = p.get("confidence", 0)

                        predictions.append({
                            "class": p.get("class", ""),
                            "confidence": round(conf, 4),
                            "confidence_percent": round(conf * 100, 2)
                        })

                # fallback
                elif "top" in main_pred:
                    conf = main_pred.get("confidence", 0)

                    predictions.append({
                        "class": main_pred.get("top", ""),
                        "confidence": round(conf, 4),
                        "confidence_percent": round(conf * 100, 2)
                    })

            except Exception as e:
                print("PARSE ERROR:", str(e))

            detection.result = result
            detection.save()

            return render(request, 'result.html', {
                'detection': detection,
                'predictions': predictions
            })

        except Exception as e:
            print("ERROR:", str(e))
            messages.error(request, "Capture failed")
            return redirect('camera_page')

    return redirect('camera_page')


# -------------------------------
# USER HISTORY
# -------------------------------
def my_results(request):
    if not request.session.get('user_id'):
        return redirect('login')

    detections = Detection.objects.filter(
        user_id=request.session['user_id']
    ).order_by('-uploaded_at')

    return render(request, 'my_results.html', {
        'detections': detections
    })
    
def upload_image(request):
    if not request.session.get('user_id'):
        return redirect('login')

    if request.method == 'POST':
        image = request.FILES.get('image')

        if not image:
            messages.error(request, "Please upload an image")
            return redirect('upload_image')

        detection = Detection.objects.create(
            user_id=request.session['user_id'],
            username=request.session['username'],
            image=image
        )

        image_path = detection.image.path

        try:
            result = model.predict(image_path).json()

            print("RESULT:", result)

            predictions = []

            try:
                main_pred = result["predictions"][0]

                if "predictions" in main_pred and len(main_pred["predictions"]) > 0:
                    for p in main_pred["predictions"]:
                        conf = p.get("confidence", 0)

                        predictions.append({
                            "class": p.get("class", ""),
                            "confidence": round(conf, 4),
                            "confidence_percent": round(conf * 100, 2)
                        })

                elif "top" in main_pred:
                    conf = main_pred.get("confidence", 0)

                    predictions.append({
                        "class": main_pred.get("top", ""),
                        "confidence": round(conf, 4),
                        "confidence_percent": round(conf * 100, 2)
                    })

            except Exception as e:
                print("PARSE ERROR:", str(e))

            detection.result = result
            detection.save()

            return render(request, 'result.html', {
                'detection': detection,
                'predictions': predictions
            })

        except Exception as e:
            print("ERROR:", str(e))
            messages.error(request, "Detection failed")
            return redirect('upload_image')

    return render(request, 'upload.html')

import cv2
import time
from django.http import StreamingHttpResponse


# -------------------------------
# LIVE CAMERA PAGE
# -------------------------------
def live_camera(request):
    if not request.session.get('user_id'):
        return redirect('login')

    return render(request, 'live_camera.html')

def run_inference_background(frame_to_process):
    global last_predictions

    try:
        

        result = live_model.predict(
        frame_to_process,   # ✅ DIRECT NUMPY FRAME
        confidence=40,
        overlap=30
        ).json()

        if "predictions" in result:
            preds = result["predictions"]

            if isinstance(preds, list):
                last_predictions = preds
            else:
                last_predictions = []

    except Exception as e:
        print(f"AI Error: {e}")
        return   # 🔥 prevent spamming server
        
# -------------------------------
# OPTIMIZED FRAME GENERATOR
# -------------------------------
import threading # Ensure this is imported at the top

def generate_frames():
    global last_predictions, frame_count, last_api_call_time
    cap = cv2.VideoCapture(0)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_count += 1

            current_time = time.time()

            if current_time - last_api_call_time > 2.0:
                last_api_call_time = current_time
            
                threading.Thread(
                    target=run_inference_background,
                    args=(frame.copy(),),
                    daemon=True
                ).start()

            # 🔥 DRAWING LOGIC
            for p in last_predictions:
                if isinstance(p, dict) and all(k in p for k in ['x', 'y', 'width', 'height']):
                    x, y, w, h = p['x'], p['y'], p['width'], p['height']
                    conf = p.get('confidence', 0)
                    label = f"{p.get('class', 'obj')} {conf:.2f}"

                    x1 = int(x - w / 2)
                    y1 = int(y - h / 2)
                    x2 = int(x + w / 2)
                    y2 = int(y + h / 2)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.rectangle(frame, (x1, y1 - 25), (x1 + 200, y1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (x1 + 5, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                else:
                    class_name = p.get('class') or p.get('top') or "Unknown"
                    confidence = p.get('confidence', 0)

                    text = f"{class_name} ({confidence:.2f})"

                    cv2.rectangle(frame, (10, 10), (400, 60), (0, 0, 0), -1)
                    cv2.putText(frame, text, (20, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

            time.sleep(0.03)

    finally:
        cap.release()

# -------------------------------
# VIDEO STREAM
# -------------------------------
def video_feed(request):
    return StreamingHttpResponse(
        generate_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )