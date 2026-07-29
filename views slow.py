import base64
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.base import ContentFile
from detector.models import Detection
import requests
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from django.http import HttpResponse
import os
from roboflow import Roboflow


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Global variables to prevent lagging
last_predictions = []
is_processing = False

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

            # 🔥 TOP RESULT
            top_component = predictions[0]["class"] if predictions else "Unknown"
            top_confidence = predictions[0]["confidence_percent"] if predictions else 0
            
            # 🔥 AI DETAILS
            ai_details = generate_component_details(top_component, top_confidence)
            
            return render(request, 'result.html', {
                'detection': detection,
                'predictions': predictions,
                'ai_details': ai_details,
                'component': top_component,
                'confidence': top_confidence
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
    global last_predictions, is_processing

    try:
        cv2.imwrite("live_temp.jpg", frame_to_process)

        result = live_model.predict("live_temp.jpg").json()

        print("Live Result:", result)

        # 🔥 HANDLE OBJECT DETECTION PROPERLY
        if "predictions" in result:
            preds = result["predictions"]

            # Ensure list
            if isinstance(preds, list):
                last_predictions = preds
            else:
                last_predictions = []

    except Exception as e:
        print(f"AI Error: {e}")

    finally:
        is_processing = False
        
# -------------------------------
# OPTIMIZED FRAME GENERATOR
# -------------------------------
import threading # Ensure this is imported at the top

def generate_frames():
    global last_predictions, is_processing
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        if not is_processing:
            is_processing = True
            thread = threading.Thread(target=run_inference_background, args=(frame.copy(),))
            thread.daemon = True
            thread.start()

        # 🔥 FIXED DRAWING LOGIC
        for p in last_predictions:
    # 🔥 OBJECT DETECTION (BOUNDING BOX)
            if isinstance(p, dict) and all(k in p for k in ['x', 'y', 'width', 'height']):
                x, y, w, h = p['x'], p['y'], p['width'], p['height']
                conf = p.get('confidence', 0)
                label = f"{p.get('class', 'obj')} {conf:.2f}"
        
                # Convert center → corner
                x1 = int(x - w / 2)
                y1 = int(y - h / 2)
                x2 = int(x + w / 2)
                y2 = int(y + h / 2)
        
                # 🔥 DRAW BOX
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
                # 🔥 LABEL BACKGROUND
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + 200, y1), (0, 255, 0), -1)
        
                # 🔥 LABEL TEXT
                cv2.putText(frame, label, (x1 + 5, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
            # 🔥 FALLBACK (CLASSIFICATION)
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
    cap.release()


# -------------------------------
# VIDEO STREAM
# -------------------------------
def video_feed(request):
    return StreamingHttpResponse(
        generate_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )
    

def generate_component_details(component, confidence):

    prompt = f"""
You are a mechanical engineering expert.

Give output STRICTLY in clean structured format:

Name:
Definition:
Confidence Score:
Main Usage (where used):
Size:
Price Range:
Working Principle:
Condition (Damaged or Not explanation):
Alternative Components:
Types:
Origin (3 lines):
Possible Parts in that location:

Component: {component}
Confidence: {confidence}
"""

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": prompt}]
    }

    response = requests.post(url, headers=headers, json=payload)
    print("GROQ STATUS:", response.status_code)
    print("GROQ RESPONSE:", response.text)

    try:
        result = response.json()
        return result['choices'][0]['message']['content']
    except:
        return "Error generating explanation"
    
    
def download_pdf(request):

    component = request.GET.get("component")
    details = request.GET.get("details")
    image_path = request.GET.get("image")

    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="MechVision_Report.pdf"'

    doc = SimpleDocTemplate(response)
    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("<b>MechVision AI Report</b>", styles['Title']))
    elements.append(Spacer(1, 20))

    elements.append(Paragraph(f"<b>Component:</b> {component}", styles['Normal']))
    elements.append(Spacer(1, 10))

    if os.path.exists(image_path):
        elements.append(Image(image_path, width=350, height=220))
        elements.append(Spacer(1, 20))

    for line in details.split("\n"):
        elements.append(Paragraph(line, styles['Normal']))
        elements.append(Spacer(1, 8))

    doc.build(elements)

    return response

