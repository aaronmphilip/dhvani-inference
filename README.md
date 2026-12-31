---
title: DHVANI Inference
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# DHVANI Inference

I separated the audio analysis from the web interface so I could run the model on a CPU and call it from a browser-facing service. This repository is the Python service behind that setup.

```mermaid
flowchart LR
    A[Audio upload] --> B[FastAPI] --> C[Audio classifier] --> D[JSON response]
```

## Run it with Docker

```sh
docker build -t dhvani-inference .
docker run --rm -p 127.0.0.1:7860:7860 dhvani-inference
```

In another terminal, use a short test recording you have permission to process.

```sh
curl http://localhost:7860/health
curl -F "audio=@sample.wav" http://localhost:7860/analyze
```

[app.py](./app.py) accepts a multipart field named `audio` up to 20 MB. It writes a temporary file and removes it after analysis. The response includes the model ID, duration, synthetic and authentic scores, an English verdict and a Hindi message.

## Which model answered?

[The Docker image](./Dockerfile) defaults to `garystafford/wav2vec2-deepfake-voice-detector`. [The analyzer](./analyzer.py) loads it on demand, so the first analysis can take longer than a health check. Set `DHVANI_MODEL_ID` to select a compatible model. Point the frontend’s `DHVANI_BACKEND_URL` at the deployed service.

A score is a model estimate. It cannot verify a speaker’s identity. I’d test short, compressed and noisy clips separately and log the model ID alongside every result.
