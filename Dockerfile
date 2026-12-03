FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_PATH=/app/models/modelo_v2.pt LOG_DIR=/app/logs
WORKDIR /app
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements-common.txt constraints-common.txt ./
RUN pip install --no-cache-dir torch==2.7.0 torchvision==0.22.0 --index-url ${TORCH_INDEX} && pip install --no-cache-dir -r requirements-common.txt && useradd --uid 10001 --create-home inspector
COPY app ./app
COPY examples ./examples
RUN mkdir -p models logs && chown -R inspector:inspector /app
USER inspector
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=120s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
