# Research/demo container for RetinaScan AI (not a production clinical deployment).
# Build: docker build -t retinascan-ai .
# Run:   docker run --rm -p 8000:8000 -v %cd%/models:/app/models retinascan-ai
FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# The container runs without a graphics card: install the CPU version of PyTorch, then
# the other packages without the two graphics card lines in requirements.txt.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 torchvision==0.20.1 \
    && grep -vE "^(torch==|torchvision==|--extra-index-url)" requirements.txt > other.txt \
    && pip install --no-cache-dir -r other.txt

COPY backend ./backend
COPY frontend ./frontend
COPY src ./src
COPY configs ./configs
COPY samples ./samples
COPY run_website.py .
COPY scripts ./scripts

ENV RETINASCAN_HOST=0.0.0.0
ENV RETINASCAN_PORT=8000
EXPOSE 8000

CMD ["python", "run_website.py"]
