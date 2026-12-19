# ---- Stage 1: Build lightweight TypeScript + Vite frontend ----
FROM node:22-alpine AS web-builder
WORKDIR /app/web
COPY web/package.json web/package-lock.json* ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- Stage 2: Build Rust authoritative server with embedded frontend ----
FROM rust:1-slim-trixie AS rust-builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config libssl-dev ca-certificates cmake g++ \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY crates/ ./crates/
COPY --from=web-builder /app/web/dist ./web/dist

RUN cargo build --release --bin slither-server

# ---- Stage 3: Minimal runtime image ----
FROM gcr.io/distroless/cc-debian13:nonroot AS runtime
WORKDIR /app

COPY --from=rust-builder /app/target/release/slither-server /app/slither-server

ENV BIND_ADDR=0.0.0.0:8080 \
    MIN_BOTS=8 \
    MAX_PLAYERS=40 \
    ARENA_RADIUS=2000 \
    TICK_RATE_HZ=30

EXPOSE 8080
ENTRYPOINT ["/app/slither-server"]
