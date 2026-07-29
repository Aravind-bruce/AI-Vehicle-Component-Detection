import json
import requests
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY_2")

def chat_home(request):
    return render(request, 'chat.html')


def build_prompt(role, question):

    base_instruction = """
Give response in this structured format:

1. Introduction
2. Key Concepts
3. Components (if applicable)
4. Working Principle
5. Applications
6. Advantages / Limitations
7. Conclusion

Use bullet points and headings.
Keep it clean and readable.
"""

    if role == "student":
        return f"""
You are a mechanical engineering tutor.
Explain in very simple terms.

{base_instruction}

Question: {question}
"""

    elif role == "engineer":
        return f"""
You are a professional mechanical engineer.
Give practical explanation.

{base_instruction}

Question: {question}
"""

    elif role == "expert":
        return f"""
You are an expert mechanical engineer.
Give deep explanation.

{base_instruction}

Question: {question}
"""

    elif role == "technician":
        return f"""
You are a technician.
Focus on troubleshooting.

{base_instruction}

Question: {question}
"""


@csrf_exempt
def ask_question(request):
    if request.method == "POST":
        try:
            data = json.loads(request.body)

            question = data.get("question")
            role = data.get("role")

            prompt = build_prompt(role, question)

            url = "https://api.groq.com/openai/v1/chat/completions"

            headers = {
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": "llama-3.3-70b-versatile",  # ✅ UPDATED
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a mechanical engineering expert chatbot."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            }

            response = requests.post(url, headers=headers, json=payload)

            print("STATUS:", response.status_code)
            print("RESPONSE:", response.text)

            if response.status_code == 200:
                result = response.json()
                reply = result['choices'][0]['message']['content']
                return JsonResponse({"response": reply})
            else:
                return JsonResponse({
                    "response": f"API Error: {response.text}"
                })

        except Exception as e:
            return JsonResponse({
                "response": f"Server Error: {str(e)}"
            })