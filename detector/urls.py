from django.urls import path
from . import views

urlpatterns = [
    path('upload/', views.upload_image, name='upload_image'),
    path('my-results/', views.my_results, name='my_results'),
    path('camera/', views.camera_page, name='camera_page'),
    path('capture/', views.capture_image, name='capture_image'),
    path('live/', views.live_camera, name='live_camera'),
    path('video-feed/', views.video_feed, name='video_feed'),
    path('download-pdf/', views.download_pdf, name='download_pdf'),
    path('dashboard/', views.dashboard, name='dashboard'),
]