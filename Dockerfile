# mcp-poison-scan in a container (CPU).
#   docker build -t mcp-poison-scan .
#   docker run --rm -v "$PWD:/work" mcp-poison-scan /work/examples/sample_tools.json
#   docker run --rm mcp-poison-scan --url https://example.com/mcp
# The model (~740 MB) is baked into the image at build time; pass --build-arg PRELOAD=0 to download it on first run.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/opt/hf
WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"
COPY pyproject.toml README.md LICENSE ./
COPY mcptp ./mcptp
RUN pip install ".[scan]"

ARG PRELOAD=1
ARG MODEL=aryennam/mcp-poison-detector
RUN if [ "$PRELOAD" = "1" ]; then python -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')"; fi

RUN useradd -m scanner && chown -R scanner /opt/hf
USER scanner
ENTRYPOINT ["mcp-poison-scan"]
CMD ["--help"]
