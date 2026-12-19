FROM docker.io/vllm/vllm-openai-xpu@sha256:b7c8b4ab73ee61fce6c6d83a7160c5169d1590ebae1d9e177aabbc3e9a2d845b
COPY overlay/vllm/models/inkling2/xpu /opt/venv/lib/python3.14/site-packages/vllm/models/inkling2/xpu
COPY overlay/vllm/models/inkling2/__init__.py /opt/venv/lib/python3.14/site-packages/vllm/models/inkling2/__init__.py
RUN sed -i '/^        "online",$/a\        "inkling2",' /opt/venv/lib/python3.14/site-packages/vllm/platforms/xpu.py
