FROM rust:1-slim AS builder

ARG RUSTFLAGS="-C target-cpu=x86-64-v3"
ENV RUSTFLAGS="${RUSTFLAGS}"

WORKDIR /build
COPY Cargo.toml Cargo.lock* ./
COPY src/ src/

# Pass --target <host-triple> so RUSTFLAGS (e.g. -C target-cpu=x86-64-v4 for AWS c7a Zen 4)
# applies only to target crates/binaries and not host build scripts (build.rs), preventing
# SIGILL on non-AVX-512 build hosts such as GitHub Actions AMD EPYC 7763 runners.
RUN HOST_TARGET="$(rustc -vV | sed -n 's/^host: //p')" && \
    cargo build --release --target "${HOST_TARGET}" --bin duck_chess && \
    cp "target/${HOST_TARGET}/release/duck_chess" /build/duck_chess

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

COPY --from=builder /build/duck_chess /app/engines/duck_chess
COPY config.docker.yml /app/config.yml.template
COPY scripts/configure_bot.py /app/configure_bot.py
COPY scripts/run_bot.py /app/run_bot.py
COPY docker-entrypoint.sh /app/docker-entrypoint.sh

RUN sed -i 's/\r$//' /app/docker-entrypoint.sh /app/configure_bot.py /app/run_bot.py && \
    chmod +x /app/docker-entrypoint.sh && \
    chown -R bot:bot /app

USER bot

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python3", "-c", "import os, sys\nme = os.getpid()\nfor d in os.listdir('/proc'):\n    if not d.isdigit() or int(d) == me:\n        continue\n    try:\n        with open(f'/proc/{d}/cmdline', 'rb') as f:\n            argv = f.read().split(bytes([0]))\n    except OSError:\n        continue\n    if any(a in (b'run_bot.py', b'lichess-bot.py') or a.endswith((b'/run_bot.py', b'/lichess-bot.py')) for a in argv[1:]):\n        sys.exit(0)\nsys.exit(1)\n"]

ENTRYPOINT ["/app/docker-entrypoint.sh"]
