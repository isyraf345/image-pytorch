FROM python:3.11-slim

# Hugging Face Spaces requires running as non-root user (uid 1000)
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Install CPU-only PyTorch first to keep the image lean and fast to build
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    python-multipart \
    numpy \
    pillow \
    scipy

# Copy application code and any model weights placed in models/
COPY --chown=user:user src ./src
COPY --chown=user:user models ./models

RUN mkdir -p /home/user/app/data && chown -R user:user /home/user/app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
