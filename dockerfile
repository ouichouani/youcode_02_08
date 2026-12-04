FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --default-timeout=300 --retries=10 tensorflow-cpu

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements.txt

RUN python -c "import nltk; nltk.download(['stopwords', 'wordnet', 'omw-1.4'], quiet=True)"

COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY models/ ./models/

EXPOSE 8501

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
