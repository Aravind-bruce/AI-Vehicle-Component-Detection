import base64
import requests
import os
import threading
import cv2
import time
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.base import ContentFile
from django.http import HttpResponse, StreamingHttpResponse
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from roboflow import Roboflow
from .models import Detection
import json
from collections import Counter
from django.db.models import Count
from .models import Detection
from .models import Detection, Report
from account.models import Account

# -------------------------------
# CONFIGURATION & KEYS
# -------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ROBOFLOW_KEY = os.getenv("ROBOFLOW_KEY")

# Global variables for live stream performance
last_predictions = []
is_processing = False

# Load Models Once
rf = Roboflow(api_key=ROBOFLOW_KEY)
project = rf.workspace().project("vehicle-resnet")
model = project.version(1).model

rf_live = Roboflow(api_key=ROBOFLOW_KEY)
project_live = rf_live.workspace("aravind-lpsys").project("vehicle-object-detection-if8ma")
live_model = project_live.version(2).model

# -------------------------------
# THE "ONE" MASTER PIPELINE
# -------------------------------

def _execute_ai_pipeline(request, detection):
    """Predicts component name first, then generates the full AI explanation."""

    image_path = detection.image.path

    try:
        # -------------------------------
        # 1. ROBOFLOW PREDICTION
        # -------------------------------
        result = model.predict(image_path).json()

        predictions = []

        if result.get("predictions"):

            top = result["predictions"][0]

            # Support both classification and object detection formats
            if isinstance(top, dict) and "predictions" in top:
                top = top["predictions"][0]

            name = top.get("class") or top.get("top") or "Mechanical Component"

            conf = round(top.get("confidence", 0) * 100, 2)

            predictions.append({
                "class": name,
                "confidence_percent": conf
            })

        else:
            name = "Unknown Part"
            conf = 0

        # -------------------------------
        # 2. LANGUAGE SUPPORT
        # -------------------------------
        language = request.GET.get("lang", "english")

        # -------------------------------
        # 3. FETCH AI DETAILS
        # -------------------------------
        ai_details = fetch_mechanical_intelligence(
            name,
            conf,
            language
        )

        # -------------------------------
        # 4. SAVE RESULT
        # -------------------------------
        detection.result = result
        detection.component_name = name
        detection.confidence_score = conf
        detection.save()

        # -------------------------------
        # 5. RETURN RESULT PAGE
        # -------------------------------
        return render(request, 'result.html', {
            'detection': detection,
            'predictions': predictions,
            'ai_details': ai_details,
            'component': name,
            'confidence': conf,
            'selected_language': language
        })

    except Exception as e:
        print(f"Pipeline Error: {e}")

        messages.error(request, "Analysis failed. Please try again.")

        return redirect('home')


# -------------------------------
# XAI + LANGUAGE SUPPORT
# -------------------------------

def fetch_mechanical_intelligence(name, confidence, language="english"):
    """Queries Groq Llama 3 for the technical breakdown."""

    # -------------------------------
    # LANGUAGE INSTRUCTION
    # -------------------------------
    if language.lower() == "tamil":

        lang_instruction = """
        IMPORTANT:
        Give the entire response ONLY in Tamil language.
        Keep technical explanations simple and understandable.
        """

    else:

        lang_instruction = """
        IMPORTANT:
        Give the entire response ONLY in English language.
        """

    # -------------------------------
    # PROMPT
    # -------------------------------
    prompt = f"""
    You are a Senior Mechanical Systems Engineer.

    Analyze the following detected component: {name}

    Detection Confidence: {confidence}%

    {lang_instruction}

    STRICTLY provide the output in this format:

    Name: {name}

    Definition:

    Primary Function:

    Price expected:

    Working Principle:

    Service Environment:

    Damage Signs:

    Maintenance:

    Size/Specs:

    Types of related component:

    Maintenance Intervals of daily, weekly, monthly:

    Alternative Components:

    Origin:
    """

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    try:

        res = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=12
        )

        return res.json()['choices'][0]['message']['content']

    except Exception as e:

        print("Groq Error:", e)

        return f"Technical data for {name} is currently unavailable."


# -------------------------------
# CORE VIEWS
# -------------------------------

def home(request):

    if request.session.get('user_id'):

        return render(request, 'home_loggedin.html', {
            'username': request.session.get('username')
        })

    return render(request, 'home_public.html')


def camera_page(request):

    if not request.session.get('user_id'):
        return redirect('login')

    return render(request, 'camera.html')


def capture_image(request):

    if not request.session.get('user_id'):
        return redirect('login')

    if request.method == 'POST':

        image_data = request.POST.get('image')

        if not image_data:

            messages.error(request, "No image captured")

            return redirect('camera_page')

        try:

            format, imgstr = image_data.split(';base64,')

            ext = format.split('/')[-1]

            file = ContentFile(
                base64.b64decode(imgstr),
                name=f'cap_{int(time.time())}.' + ext
            )

            detection = Detection.objects.create(
                user_id=request.session['user_id'],
                username=request.session['username'],
                image=file
            )

            return _execute_ai_pipeline(request, detection)

        except Exception as e:

            print("Capture Error:", e)

            messages.error(request, "Capture failed")

            return redirect('camera_page')

    return redirect('camera_page')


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

        return _execute_ai_pipeline(request, detection)

    return render(request, 'upload.html')


def my_results(request):

    if not request.session.get('user_id'):
        return redirect('login')

    detections = Detection.objects.filter(
        user_id=request.session['user_id']
    ).order_by('-uploaded_at')

    # -------------------------------
    # DISPLAY CONFIDENCE
    # -------------------------------
    for d in detections:

        d.display_confidence = "0.00"

        if d.result and "predictions" in d.result:

            try:

                raw_conf = d.result["predictions"][0].get(
                    "confidence",
                    0
                )

                d.display_confidence = "{:.2f}".format(raw_conf * 100)

            except (IndexError, KeyError, TypeError):
                pass

    return render(request, 'my_results.html', {
        'detections': detections
    })


# -------------------------------
# LIVE FEED & STREAMING
# -------------------------------

def live_camera(request):

    if not request.session.get('user_id'):
        return redirect('login')

    return render(request, 'live_camera.html')


def run_inference_background(frame_to_process):

    global last_predictions
    global is_processing

    try:

        cv2.imwrite("live_temp.jpg", frame_to_process)

        result = live_model.predict("live_temp.jpg").json()

        if "predictions" in result:

            last_predictions = (
                result["predictions"]
                if isinstance(result["predictions"], list)
                else []
            )

    except Exception as e:

        print(f"Live AI Error: {e}")

    finally:

        is_processing = False


def generate_frames():

    global last_predictions
    global is_processing

    cap = cv2.VideoCapture(0)

    while True:

        success, frame = cap.read()

        if not success:
            break

        if not is_processing:

            is_processing = True

            threading.Thread(
                target=run_inference_background,
                args=(frame.copy(),),
                daemon=True
            ).start()

        for p in last_predictions:

            if isinstance(p, dict) and all(
                k in p for k in ['x', 'y', 'width', 'height']
            ):

                x, y, w, h = (
                    p['x'],
                    p['y'],
                    p['width'],
                    p['height']
                )

                x1, y1 = int(x - w / 2), int(y - h / 2)

                x2, y2 = int(x + w / 2), int(y + h / 2)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"{p.get('class')} {p.get('confidence',0):.2f}",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            else:

                text = f"{p.get('class', 'Scanning...')} ({p.get('confidence', 0):.2f})"

                cv2.putText(
                    frame,
                    text,
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        _, buffer = cv2.imencode('.jpg', frame)

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + buffer.tobytes()
            + b'\r\n'
        )

    cap.release()


def video_feed(request):

    return StreamingHttpResponse(
        generate_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )
    
def download_pdf(request):

    detection_id = request.GET.get("detection_id")

    try:
        detection = Detection.objects.get(id=detection_id)

    except Detection.DoesNotExist:
        return HttpResponse(
            "Detection Record Not Found",
            status=404
        )

    component = request.GET.get(
        "component",
        "Unknown Component"
    )

    details = request.GET.get(
        "details",
        ""
    )

    image_path = detection.image.path

    # -----------------------------------
    # UPDATE DETECTION
    # -----------------------------------

    detection.component_name = component

    detection.save()

    # -----------------------------------
    # REPORTLAB IMPORTS
    # -----------------------------------

    import io

    from reportlab.lib import colors

    from reportlab.lib.pagesizes import A4

    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Image,
        Spacer,
        Table,
        TableStyle
    )

    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle
    )

    # -----------------------------------
    # PDF BUFFER
    # -----------------------------------

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    elements = []

    # -----------------------------------
    # COLORS
    # -----------------------------------

    primary_blue = colors.HexColor("#2563eb")

    slate_dark = colors.HexColor("#1e293b")

    border_color = colors.HexColor("#e2e8f0")

    bg_light = colors.HexColor("#f8fafc")

    # -----------------------------------
    # STYLES
    # -----------------------------------

    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=primary_blue,
        spaceAfter=10,
        fontName='Helvetica-Bold',
        alignment=1
    )

    subtitle_style = ParagraphStyle(
        'SubStyle',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.gray,
        alignment=1,
        spaceAfter=20
    )

    label_style = ParagraphStyle(
        'LabelStyle',
        parent=styles['Normal'],
        fontSize=11,
        fontName='Helvetica-Bold',
        textColor=slate_dark
    )

    value_style = ParagraphStyle(
        'ValueStyle',
        parent=styles['Normal'],
        fontSize=11,
        fontName='Helvetica',
        textColor=colors.black,
        leading=14
    )

    # -----------------------------------
    # TITLE
    # -----------------------------------

    elements.append(
        Paragraph(
            "MECHVISION AI DIAGNOSTICS",
            title_style
        )
    )

    elements.append(
        Paragraph(
            f"Official Technical Analysis: {detection.username.upper()}",
            subtitle_style
        )
    )

    elements.append(Spacer(1, 10))

    # -----------------------------------
    # IMAGE
    # -----------------------------------

    if image_path and os.path.exists(image_path):

        try:

            img = Image(
                image_path,
                width=400,
                height=250
            )

            elements.append(img)

            elements.append(Spacer(1, 20))

        except:
            pass

    # -----------------------------------
    # BASIC TABLE
    # -----------------------------------

    id_data = [

        [
            Paragraph(
                "<b>Component Name:</b>",
                label_style
            ),

            Paragraph(
                component.upper(),
                value_style
            )
        ],

        [
            Paragraph(
                "<b>System Operator:</b>",
                label_style
            ),

            Paragraph(
                detection.username,
                value_style
            )
        ],

        [
            Paragraph(
                "<b>Report Date:</b>",
                label_style
            ),

            Paragraph(
                time.strftime("%d %B %Y"),
                value_style
            )
        ]
    ]

    id_table = Table(
        id_data,
        colWidths=[150, 350]
    )

    id_table.setStyle(TableStyle([

        ('BACKGROUND', (0, 0), (-1, 0), bg_light),

        ('GRID', (0, 0), (-1, -1), 0.5, border_color),

        ('PADDING', (0, 0), (-1, -1), 10),

    ]))

    elements.append(id_table)

    elements.append(Spacer(1, 20))

    # -----------------------------------
    # TECHNICAL SECTION
    # -----------------------------------

    elements.append(
        Paragraph(
            "<b>TECHNICAL SPECIFICATIONS</b>",
            label_style
        )
    )

    elements.append(Spacer(1, 10))

    detail_rows = []

    lines = details.split("\n")

    for line in lines:

        if ":" in line:

            label, content = line.split(":", 1)

            detail_rows.append([

                Paragraph(
                    f"<b>{label.strip()}</b>",
                    label_style
                ),

                Paragraph(
                    content.strip(),
                    value_style
                )
            ])

    if detail_rows:

        t = Table(
            detail_rows,
            colWidths=[150, 350]
        )

        t.setStyle(TableStyle([

            ('VALIGN', (0, 0), (-1, -1), 'TOP'),

            ('LINEBELOW', (0, 0), (-1, -1), 0.5, border_color),

            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),

            ('TOPPADDING', (0, 0), (-1, -1), 12),

        ]))

        elements.append(t)

    elements.append(Spacer(1, 40))

    elements.append(
        Paragraph(
            "This report was autonomously generated by MechVision AI.",
            subtitle_style
        )
    )

    # -----------------------------------
    # BUILD PDF
    # -----------------------------------

    doc.build(elements)

    pdf_bytes = buffer.getvalue()

    buffer.seek(0)

    # -----------------------------------
    # FILE NAME
    # -----------------------------------

    pdf_filename = (
        f"Report_{detection.username}_{detection.id}.pdf"
    )

    # -----------------------------------
    # SAVE INTO DETECTION TABLE
    # -----------------------------------

    detection.pdf_report.save(
        pdf_filename,
        ContentFile(pdf_bytes),
        save=True
    )

    # -----------------------------------
    # SAVE INTO REPORT TABLE
    # -----------------------------------

    report_obj, created = Report.objects.get_or_create(
        detection=detection,

        defaults={
            'username': detection.username
        }
    )

    report_obj.pdf_file.save(
        pdf_filename,
        ContentFile(pdf_bytes),
        save=True
    )

    # -----------------------------------
    # RETURN PDF
    # -----------------------------------

    response = HttpResponse(
        pdf_bytes,
        content_type='application/pdf'
    )

    response['Content-Disposition'] = (
        f'attachment; filename="{pdf_filename}"'
    )

    return response

def dashboard(request):

    # -------------------------------
    # SESSION CHECK
    # -------------------------------

    uid = request.session.get('user_id')

    if not uid:
        return redirect('login')

    try:

        uid = int(uid)

        operator = Account.objects.get(id=uid)

    except (ValueError, TypeError, Account.DoesNotExist):

        return redirect('login')

    # -------------------------------
    # ALL USER SCANS
    # -------------------------------

    user_scans_all = Detection.objects.filter(
        user_id=uid
    ).order_by('uploaded_at')

    total_count = user_scans_all.count()

    # -------------------------------
    # PIE CHART DATA
    # -------------------------------

    all_detected_names = []

    for scan in user_scans_all:

        name = scan.component_name

        if not name and scan.result:

            try:

                data = (
                    json.loads(scan.result)
                    if isinstance(scan.result, str)
                    else scan.result
                )

                name = (
                    data['predictions'][0].get('top')
                    or data['predictions'][0].get('class')
                )

            except:
                name = None

        if name:

            all_detected_names.append(
                name.strip().title()
            )

        else:

            all_detected_names.append("Unidentified")

    counts = Counter(all_detected_names)

    pie_labels = list(counts.keys())

    pie_data = list(counts.values())

    # -------------------------------
    # WAVE GRAPH DATA
    # -------------------------------

    trend_scans = user_scans_all.order_by(
        '-uploaded_at'
    )[:15][::-1]

    wave_labels = []

    wave_data = []

    for scan in trend_scans:

        wave_labels.append(f"ID_{scan.id}")

        score = scan.confidence_score

        if (not score or score == 0) and scan.result:

            try:

                data = (
                    json.loads(scan.result)
                    if isinstance(scan.result, str)
                    else scan.result
                )

                score = float(
                    data['predictions'][0].get(
                        'confidence',
                        0
                    )
                ) * 100

            except:
                score = 0

        wave_data.append(round(score, 2))

    # -------------------------------
    # RECENT SCANS
    # -------------------------------

    recent_five = user_scans_all.order_by(
        '-uploaded_at'
    )[:5]

    formatted_scans = []

    for index, scan in enumerate(recent_five):

        comp_name = scan.component_name

        conf_score = scan.confidence_score

        if scan.result:

            try:

                data = (
                    json.loads(scan.result)
                    if isinstance(scan.result, str)
                    else scan.result
                )

                if not comp_name:

                    comp_name = (
                        data['predictions'][0].get('top')
                        or data['predictions'][0].get('class')
                    )

                if not conf_score or conf_score == 0:

                    conf_score = float(
                        data['predictions'][0].get(
                            'confidence',
                            0
                        )
                    ) * 100

            except:
                pass

        formatted_scans.append({

            'sno': index + 1,

            'file_name': (
                os.path.basename(scan.image.name)
                if scan.image else "No_File"
            ),

            'component': (
                comp_name if comp_name else "Unknown"
            ),

            'confidence': (
                round(conf_score, 1)
                if conf_score else 0.0
            ),

            'image_url': (
                scan.image.url if scan.image else "#"
            ),
        })

    # -------------------------------
    # LAST 5 PDF REPORTS
    # -------------------------------

    all_reports = Detection.objects.filter(
        user_id=uid,
        report__isnull=False
    ).order_by('-uploaded_at')[:5]

    formatted_pdfs = []

    for index, scan in enumerate(all_reports):

        try:

            formatted_pdfs.append({

                'sno': index + 1,

                'component': (
                    scan.component_name
                    if scan.component_name
                    else "Industrial Report"
                ),

                'pdf_url': scan.report.pdf_file.url,

                'date': scan.uploaded_at.strftime("%d %b, %Y")

            })

        except:
            pass

    # -------------------------------
    # CONTEXT
    # -------------------------------

    context = {

        'operator': operator,

        'scans': formatted_scans,

        'pdfs': formatted_pdfs,

        'total_count': total_count,

        'pie_labels': json.dumps(pie_labels),

        'pie_data': json.dumps(pie_data),

        'wave_labels': json.dumps(wave_labels),

        'wave_data': json.dumps(wave_data),
    }

    return render(
        request,
        'dashboard.html',
        context
    )