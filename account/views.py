from django.shortcuts import render, redirect
from django.contrib import messages
from .models import Account


# 🔹 SIGNUP
def signup_view(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        confirm_password = request.POST.get('confirm_password')

        # Validation
        if not username or not email or not password:
            messages.error(request, "All fields are required")
            return redirect('signup')

        if password != confirm_password:
            messages.error(request, "Passwords do not match")
            return redirect('signup')

        if Account.objects.filter(username=username).exists():
            messages.error(request, "Username already exists")
            return redirect('signup')

        if Account.objects.filter(email=email).exists():
            messages.error(request, "Email already registered")
            return redirect('signup')

        # Save user
        user = Account(username=username, email=email)
        user.set_password(password)
        user.save()

        messages.success(request, "Account created successfully")
        return redirect('login')

    return render(request, 'signup.html')


# 🔹 LOGIN
def login_view(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        try:
            user = Account.objects.get(username=username)

            if user.check_password(password):
                request.session['user_id'] = user.id
                request.session['username'] = user.username

                messages.success(request, "Login successful")
                return redirect('home')
            else:
                messages.error(request, "Invalid password")

        except Account.DoesNotExist:
            messages.error(request, "User not found")

        return redirect('login')

    return render(request, 'login.html')


# 🔹 LOGOUT
def logout_view(request):
    request.session.flush()
    return redirect('home')