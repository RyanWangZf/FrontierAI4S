FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates ripgrep && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /workspace/submission /workspace/research && chmod -R 777 /workspace
WORKDIR /workspace
