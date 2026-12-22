# Image of the QuestionForge website for a Hugging Face Docker Space (CPU).
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH HOST=0.0.0.0 PORT=7860 KERAS_BACKEND=jax PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# The two base models come from a private Hugging Face model repository:
# MODEL_REPO is a variable of the Space, HF_TOKEN (read-only) is a secret of the Space.
# Downloading them while building means the website starts faster after it slept.
ARG MODEL_REPO
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=true \
    HF_TOKEN=$(cat /run/secrets/HF_TOKEN) python -c "from huggingface_hub import snapshot_download as d; d('$MODEL_REPO', local_dir='artifacts')"

COPY --chown=user . .
EXPOSE 7860
CMD ["python", "web/server.py"]
