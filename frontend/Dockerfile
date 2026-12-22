FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY frontend/requirements.txt ./frontend/requirements.txt
RUN python -m pip install --upgrade pip && python -m pip install -r ./frontend/requirements.txt

COPY frontend/ ./frontend/
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

CMD ["sh", "-c", "python -m streamlit run frontend/app.py --server.port=${PORT:-8501}"]
