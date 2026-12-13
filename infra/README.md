# DuckChess AWS Infrastructure

Terraform config for running DuckChess on AWS (GitHub Actions OIDC, no open inbound ports, SSM-only access).

## List of things

- **Lichess Bot (`duckchess-lichess-bot`)**: 24/7 `c7a.xlarge` EC2 running the Dockerized `lichess-bot` + `duck_chess` engine.
- **SPRT Worker Template (`duckchess-sprt-worker`)**: Ephemeral `c7a.16xlarge` (64 vCPU) template for `fastchess` runs.
- **GPU Training Template (`duckchess-train-worker`)**: Ephemeral `g6.2xlarge` (NVIDIA L4, `g5.2xlarge` A10G fallback) with local NVMe for `bullet` NNUE training.
- **Storage & Registry**: ECR repo (`duckchess-bot`) and private S3 bucket (`duckchess-artifacts-<account>-<region>`) for datasets, books, models, checkpoints, and SPRT logs.
- **Secret**: SSM Parameter Store `/duckchess/lichess-token` (`SecureString`).
