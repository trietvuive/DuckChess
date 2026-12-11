FROM rust:1-slim AS builder

WORKDIR /build
COPY Cargo.toml Cargo.lock* ./
COPY src/ src/

ENV RUSTFLAGS="-C target-cpu=x86-64-v3"
RUN cargo build --release --bin duck_chess

# -------------------------------------------------------------------

FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git . && \
    pip install --no-cache-dir -r requirements.txt && \
    rm -rf /app/.git && \
    apt-get purge -y --auto-remove git && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 10001 bot && mkdir -p /app/engines

COPY --from=builder /build/target/release/duck_chess /app/engines/duck_chess
COPY config.docker.yml /app/config.yml.template
COPY scripts/configure_bot.py /app/configure_bot.py
COPY docker-entrypoint.sh /app/docker-entrypoint.sh

RUN sed -i 's/\r$//' /app/docker-entrypoint.sh /app/configure_bot.py && \
    chmod +x /app/docker-entrypoint.sh && \
    chown -R bot:bot /app

USER bot

ENTRYPOINT ["/app/docker-entrypoint.sh"]
