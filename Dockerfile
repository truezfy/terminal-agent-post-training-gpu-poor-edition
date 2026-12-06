ARG VLLM_IMAGE=vllm/vllm-openai:v0.25.1
FROM ${VLLM_IMAGE}

USER root
RUN apt-get update && apt-get install -y --no-install-recommends bubblewrap git && rm -rf /var/lib/apt/lists/*
RUN ln -s "$(command -v python3)" /usr/local/bin/python \
    && python -m pip install --no-cache-dir \
    'verl==0.9.1' 'transformers==5.10.4' 'peft==0.22.0' \
    'ray[default]==2.60.1' 'datasets==5.2.0' 'accelerate==1.16.0' \
    'tensordict==0.10.0' 'torchdata==0.11.0' 'pandas==3.0.6' \
    'flash-linear-attention==0.6.0' matplotlib
WORKDIR /workspace/project
COPY code/ ./code/
COPY scripts/ ./scripts/
COPY results/ ./results/
ENV PYTHONPATH=/workspace/project/code PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["/bin/bash"]
