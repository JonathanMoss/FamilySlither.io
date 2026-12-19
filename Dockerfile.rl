# Optional RL training container for `docker compose --profile rl-train run rl-train`
FROM python:3.12-slim-bookworm

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

ENV PATH="/root/.cargo/bin:${PATH}"

COPY Cargo.toml Cargo.lock ./
COPY crates/slither-core ./crates/slither-core
COPY crates/slither-py ./crates/slither-py
COPY rl/ ./rl/

RUN pip install --no-cache-dir -r rl/requirements.txt \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && maturin build --release -m crates/slither-py/Cargo.toml -o /tmp/wheels \
    && pip install --no-cache-dir /tmp/wheels/slither_py-*.whl \
    && rm -rf /tmp/wheels target

ENV PYTHONPATH=/app/rl
ENTRYPOINT ["python", "rl/train_ppo.py"]
CMD ["--num-envs", "32", "--total-timesteps", "200000", "--export-onnx", "/models/slither_ppo.onnx"]
