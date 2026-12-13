# DuckChess AWS Infrastructure

Terraform config for running DuckChess on AWS (GitHub Actions OIDC, no open inbound ports, SSM-only access).

## What's Provisioned

- **Lichess Bot (`duckchess-lichess-bot`)**: 24/7 `c7a.xlarge` EC2 running the Dockerized `lichess-bot` + `duck_chess` engine.
- **SPRT Worker Template (`duckchess-sprt-worker`)**: Ephemeral `c7a.16xlarge` (64 vCPU) template for `fastchess` runs.
- **GPU Training Template (`duckchess-train-worker`)**: Ephemeral `g6.2xlarge` (NVIDIA L4, `g5.2xlarge` A10G fallback) with local NVMe for `bullet` NNUE training.
- **Storage & Registry**: ECR repo (`duckchess-bot`) and private S3 bucket (`duckchess-artifacts-<account>-<region>`) for datasets, books, models, checkpoints, and SPRT logs.
- **Secret**: SSM Parameter Store `/duckchess/lichess-token` (`SecureString`).

## Setup

1. **Install tools**: AWS CLI v2, Terraform, and optionally `gh` + AWS Session Manager plugin.
2. **Apply Terraform**:
   ```powershell
   cd infra
   Copy-Item terraform.tfvars.example terraform.tfvars
   # Edit terraform.tfvars (set create_oidc_provider = false if GitHub OIDC already exists in your account)
   terraform init
   terraform apply
   ```
   *(State is local in `infra/terraform.tfstate` — don't commit `.tfstate` or `terraform.tfvars`.)*
3. **Set the Lichess token in SSM** (once; Terraform ignores future value changes):
   ```powershell
   aws ssm put-parameter --name "/duckchess/lichess-token" --type "SecureString" --value "<YOUR_TOKEN>" --overwrite --region us-east-1
   ```
4. **Set the 4 GitHub repo variables** (`AWS_ROLE_ARN`, `AWS_REGION`, `AWS_ECR_REPOSITORY`, `AWS_ARTIFACTS_BUCKET`):
   ```powershell
   $vars = terraform output -json github_repository_variables | ConvertFrom-Json
   gh variable set AWS_ROLE_ARN         --repo trietvuive/DuckChess --body $vars.AWS_ROLE_ARN
   gh variable set AWS_REGION           --repo trietvuive/DuckChess --body $vars.AWS_REGION
   gh variable set AWS_ECR_REPOSITORY   --repo trietvuive/DuckChess --body $vars.AWS_ECR_REPOSITORY
   gh variable set AWS_ARTIFACTS_BUCKET --repo trietvuive/DuckChess --body $vars.AWS_ARTIFACTS_BUCKET
   ```

## Workflows

- **Deploy Lichess Bot** (`.github/workflows/deploy-bot.yml`): Auto-runs after `CI` succeeds on `master` (or via manual dispatch). Builds for Zen 4 (`x86-64-v4`), pushes to ECR, and rolls the container on EC2 over SSM.
- **AWS SPRT** (`.github/workflows/aws-sprt.yml`): Manual dispatch. Spins up a `c7a.16xlarge` Spot worker (On-Demand fallback), runs `fastchess`, uploads logs to S3, and terminates on exit.
- **AWS GPU NNUE Training** (`.github/workflows/aws-train.yml`): Manual dispatch. Spins up a `g6.2xlarge` Spot worker (`g5.2xlarge` fallback), caches `linrock/test80-2024` datasets in S3 and decompresses onto local NVMe, syncs checkpoints to S3 with Spot-interruption handling (resumable via `resume_run_id`), uploads `net.bin` + logs, and terminates on exit.

## Quick Ops

Connect to the bot host over SSM (no SSH):

```powershell
aws ssm start-session --target (terraform output -raw bot_instance_id) --region us-east-1
```

Inspect logs on the host:

```bash
sudo docker ps
sudo docker logs --tail 100 -f duck-chess-bot
```

To resize the bot (e.g. `c7a.xlarge` → `c7a.2xlarge`), change `bot_instance_type` in `infra/terraform.tfvars`, run `terraform apply`, and re-run **Deploy Lichess Bot** with updated `threads`/`hash`.
