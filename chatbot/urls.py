from django.urls import path
from . import views

urlpatterns = [
    path('chat_home/', views.chat_home, name='chat_home'),
    path('ask/', views.ask_question, name='ask_question'),
]