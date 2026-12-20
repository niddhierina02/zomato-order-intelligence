FROM python:3.12-slim

WORKDIR /app

# dependencies first, so this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# code, models and the small data files the API needs
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY data/restaurants.csv data/help_center.json data/rag_config.json data/
COPY reports/_eta_metrics.json reports/_eta_metrics.json

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
