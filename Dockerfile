# 1. සැහැල්ලු Linux + Python 3.11 පද්ධතියක් ලබා ගැනීම
FROM python:3.11-slim

# 2. Python log messages පමාවකින් තොරව terminal එකේ පෙන්වීමට සැකසීම
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Container එක ඇතුළත '/app' නමින් ප්‍රධාන folder එක සෑදීම
WORKDIR /app

# 4. OpenCV image processing සඳහා අවශ්‍ය Linux system drivers install කිරීම
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 5. Libraries ලැයිස්තුව copy කර install කිරීම
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. අපේ code files සහ train කළ AI models container එක තුළට copy කිරීම
COPY app.py .
COPY src/ ./src/
COPY models/ ./models/

# 7. Streamlit web app එක ක්‍රියාත්මක වන Port 8501 විවෘත කිරීම
EXPOSE 8501

# 8. Container එක start වූ සැණින් web app එක run කිරීම
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]