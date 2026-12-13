# DuckChess AWS Infrastructure (Terraform)

Infrastructure-as-Code for running **DuckChess** on AWS with keyless GitHub Actions OIDC, zero open inbound ports (AWS SSM-only management), and strict cost guardrails:

- **24/7 Lichess Bot EC2** (`duckchess-lichess-bot`, default `c7a.xlarge` — 4 dedicated AMD Zen 4 vCPUs, 8 GiB RAM) running the Dockerized `lichess-bot` + `duck_chess` engine.
- **Ephemeral 64-vCPU SPRT Worker Launch Template** (`duckchess-sprt-worker`, default `c7a.16xlarge`) for fast `fastchess` SPRT runs with Spot + On-Demand fallback and OS-level self-destruct timers.
- **Ephemeral GPU NNUE Training Worker Launch Template** (`duckchess-train-worker`, default `g6.2xlarge` — NVIDIA L4 24 GiB VRAM, 8 vCPUs, 32 GiB RAM, 450 GB local NVMe; with `g5.2xlarge` A10G Spot fallback) using the AWS Deep Learning Base OSS Nvidia Driver GPU AMI.
- **ECR Repository** (`duckchess-bot`, lifecycle policy keeping the last 10 images) & **S3 Artifacts Bucket** (`duckchess-artifacts-<account>-<region>`, private SSE-S3, expiring `sprt-logs/` after 30 days and `checkpoints/` after 60 days while retaining `datasets/`, `books/`, and `models/`).
- **SSM Parameter Store Secret** (`/duckchess/lichess-token`, `SecureString`) so the Lichess token is never stored in GitHub or Docker images.
- **AWS Budgets Monthly Guardrail** (email alerts at 50%, 80%, 100% actual and 100% forecasted monthly spend).

---

## Estimated Monthly Cost (`us-east-1`)

Designed to deliver strong performance while staying comfortably within **~$200–450/mo** (well below ~$1,200/mo credit headroom):

| Component | Instance / Resource | Pricing Model | Est. Cost |
|---|---|---|---|
| 24/7 Lichess Bot | `c7a.xlarge` (4 Zen 4 vCPU, 8 GiB RAM, 30 GB `gp3`) | On-Demand 24/7 | ~$148/mo (+ ~$2.40 EBS) |
| Optional Bot Upgrade | `c7a.2xlarge` (8 Zen 4 vCPU, 16 GiB RAM) | On-Demand 24/7 | ~$296/mo |
| Ephemeral SPRT Worker | `c7a.16xlarge` (64 Zen 4 vCPU, 50 GB `gp3`) | Spot (~$0.90–1.30/hr) / On-Demand (~$3.28/hr) | ~$1–2 per 30–60 min run |
| Ephemeral GPU Trainer | `g6.2xlarge` (NVIDIA L4 24 GiB, 8 vCPU, 32 GiB RAM, 450 GB NVMe, 150 GB `gp3`); `g5.2xlarge` A10G fallback | Spot (~$0.71–0.91/hr; `g5.2xlarge` ~$0.50–0.75/hr) / On-Demand (~$0.98/hr) | ~$2.50–4.50 per 3–5 hr run |
| Storage & Logs | S3 artifacts (compressed `.zst` multi-month datasets ~$0.50–1/mo) + ECR (10 images) + CloudWatch (30d) | Pay-as-you-go | ~$3–10/mo |
| **Typical Total** | **24/7 `c7a.xlarge` + ~40 SPRT runs + ~15 GPU runs/mo** | **Mixed** | **~$230–340/mo** |

---

## 1. Install Prerequisites

### Windows (PowerShell + `winget`)

```powershell
winget install -e --id Amazon.AWSCLI
winget install -e --id Hashicorp.Terraform
# Optional: GitHub CLI (for setting repo variables from terminal)
winget install -e --id GitHub.cli
# Optional: SSM Session Manager plugin (for shell access to EC2 with zero SSH ports)
winget install -e --id Amazon.SessionManagerPlugin
```

Restart your terminal after installation, then verify:

```powershell
aws --version
terraform version
```

### macOS / Linux

- **macOS (Homebrew)**: `brew install awscli terraform gh`
- **Ubuntu/Debian**: install AWS CLI v2 from AWS docs and Terraform from HashiCorp's apt repository.

---

## 2. Configure AWS Credentials & Apply Terraform

1. Authenticate your local AWS CLI (use an IAM admin user or SSO profile):

   ```powershell
   aws configure
   # Verify caller identity:
   aws sts get-caller-identity
   ```

2. Create your local `terraform.tfvars` from the example:

   ```powershell
   cd infra
   Copy-Item terraform.tfvars.example terraform.tfvars
   ```

   Edit `infra/terraform.tfvars`:
   - Set `budget_alert_email` to your email address (or `""` to skip AWS Budgets).
   - Keep `monthly_budget_usd = "1500"` (or adjust to fit your existing AWS account spend + DuckChess budget).
   - **Important**: If your AWS account *already* has an IAM OIDC provider for `https://token.actions.githubusercontent.com`, set:
     ```hcl
     create_oidc_provider = false
     ```
     You can check with:
     ```powershell
     aws iam list-open-id-connect-providers
     ```

3. Initialize, review, and apply:

   ```powershell
   terraform init
   terraform plan
   terraform apply
   ```

   > **Note on Terraform State**: By default state is stored locally in `infra/terraform.tfstate` (do not commit `.tfstate` or `terraform.tfvars` to git). For multi-machine management, you can configure an S3 Terraform backend later.

4. Print the outputs you will need for GitHub Actions:

   ```powershell
   terraform output
   ```

---

## 3. Store the Lichess Bot Token in SSM Parameter Store

Terraform creates `/duckchess/lichess-token` with a placeholder value `"REPLACE_ME"` and `ignore_changes = [value]`, so subsequent `terraform apply` runs will **never** overwrite your secret.

Set the real token once from your terminal (replace `<YOUR_LICHESS_BOT_TOKEN>`):

```powershell
aws ssm put-parameter `
  --name "/duckchess/lichess-token" `
  --type "SecureString" `
  --value "<YOUR_LICHESS_BOT_TOKEN>" `
  --overwrite `
  --region us-east-1
```

(On bash/zsh, replace backticks `` ` `` with backslashes `\`.)

---

## 4. Configure GitHub Repository Variables

No static AWS access keys are needed—GitHub Actions authenticates via OIDC using `duckchess-github-actions`.

Add these **4 Repository Variables** in GitHub under **Settings → Secrets and variables → Actions → Variables** (values are printed by `terraform output github_repository_variables`):

| Variable Name | Value (from `terraform output`) |
|---|---|
| `AWS_ROLE_ARN` | `github_actions_role_arn` (e.g. `arn:aws:iam::<acct>:role/duckchess-github-actions`) |
| `AWS_REGION` | `us-east-1` (or your `aws_region`) |
| `AWS_ECR_REPOSITORY` | `duckchess-bot` |
| `AWS_ARTIFACTS_BUCKET` | `artifacts_bucket_name` (e.g. `duckchess-artifacts-<acct>-us-east-1`) |

Or set them in one shot using GitHub CLI (`gh`):

```powershell
$vars = terraform output -json github_repository_variables | ConvertFrom-Json
gh variable set AWS_ROLE_ARN         --repo trietvuive/DuckChess --body $vars.AWS_ROLE_ARN
gh variable set AWS_REGION           --repo trietvuive/DuckChess --body $vars.AWS_REGION
gh variable set AWS_ECR_REPOSITORY   --repo trietvuive/DuckChess --body $vars.AWS_ECR_REPOSITORY
gh variable set AWS_ARTIFACTS_BUCKET --repo trietvuive/DuckChess --body $vars.AWS_ARTIFACTS_BUCKET
```

---

## 5. Triggering Deployments & Ephemeral AWS Jobs

### 24/7 Lichess Bot Auto-Deploy (`.github/workflows/deploy-bot.yml`)

- **Automatic**: Runs whenever the `CI` workflow succeeds on `master`. Builds the Docker image with Zen 4 AVX-512 flags (`-C target-cpu=x86-64-v4`), pushes to ECR (`duckchess-bot`), and updates the `duck-chess-bot` container on the EC2 instance over AWS SSM.
- **Manual**: GitHub → **Actions** → **Deploy Lichess Bot** → **Run workflow** (supports custom `ref`, `threads` [default `3`], `hash` [default `1024`], and `rustflags`).

### Ephemeral 64-vCPU AWS SPRT (`.github/workflows/aws-sprt.yml`)

- GitHub → **Actions** → **AWS SPRT** → **Run workflow**.
- Choose `base_ref` (default `master`), `head_ref`, `tc` (`10+0.1`), `elo0`/`elo1`, `concurrency` (`60`), `instance_type` (`c7a.16xlarge`), `use_spot` (`true` with automatic On-Demand fallback), and `max_minutes` (`90`).
- Launches from `duckchess-sprt-worker`, sets an OS-level `systemd-run` auto-poweroff guardrail (which terminates the instance because `instance_initiated_shutdown_behavior = "terminate"`), uploads logs to `s3://<bucket>/sprt-logs/<run-id>/`, and terminates the instance in an `if: always()` cleanup step.

### Ephemeral GPU NNUE Training (`.github/workflows/aws-train.yml`)

- GitHub → **Actions** → **AWS GPU NNUE Training** → **Run workflow**.
- Choose `ref`, `superbatches`, `s3_dataset_prefix` (default `datasets/test80-2024/`), `validation_dataset_key` (default `datasets/test80-2024-val.binpack`), `buffer_mb` (default `6144` MiB), `resume_run_id` (optional previous run ID to resume via `--resume`), `instance_type` (default `g6.2xlarge`), `fallback_instance_type` (default `g5.2xlarge`), `use_spot` (`true`: tries Spot `g6.2xlarge` → Spot `g5.2xlarge` → On-Demand fallback if On-Demand quota is available), and `max_hours` (`5`).
- Launches from `duckchess-train-worker`, auto-detects and uses the free **450 GB local NVMe instance store** (`/opt/dlami/nvme` or formats/mounts `/dev/nvme1n1` at `/mnt/nvme`, falling back cleanly to EBS if absent), syncs multi-month `.binpack.zst` datasets from `s3://<bucket>/datasets/test80-2024/` (auto-populating Jan–Apr 2024 + held-out May 2024 validation from HuggingFace `linrock/test80-2024` on first run and caching compressed `.zst` in S3 for ~$0.50–1/mo), and decompresses in parallel onto local NVMe.
- Protects Spot runs against unexpected 2-minute AWS Spot reclamation with a background loop that syncs checkpoints to `s3://<bucket>/checkpoints/<run-id>/` every 10 minutes (60-day lifecycle TTL) and polls the EC2 IMDSv2 Spot interruption endpoint (`/latest/meta-data/spot/instance-action`) every 5 seconds to trigger an immediate emergency checkpoint + log upload. Interrupted runs can be resumed seamlessly by passing `resume_run_id`.
- Uploads trained `net.bin`, logs, and summary to `s3://<bucket>/models/<run-id>/` and as a GitHub Actions artifact, and always terminates the GPU instance on completion or failure.
- **AWS GPU Service Quotas (`us-east-1`)**:
  - **All G and VT Spot Instance Requests (`L-3819A6DF`)**: Approved at **`8` vCPUs** — fits 1× `g6.2xlarge` (NVIDIA L4, 8 vCPUs) or 1× `g5.2xlarge` (NVIDIA A10G, 8 vCPUs) Spot worker.
  - **Running On-Demand G and VT instances (`L-DB2E81BA`)**: Optional for On-Demand fallback (requires `>= 8` vCPUs for `g6.2xlarge`/`g5.2xlarge`, or `>= 4` vCPUs for `g6.xlarge`/`g5.xlarge`). When `L-DB2E81BA` is `0`, the workflow relies on Spot `g6.2xlarge` with automatic Spot `g5.2xlarge` fallback.

---

## 6. Operations & Maintenance

### Connect to the 24/7 Bot Without SSH (AWS SSM Session Manager)

```powershell
$botId = terraform output -raw bot_instance_id
aws ssm start-session --target $botId --region us-east-1
```

Once connected, inspect the bot container:

```bash
sudo docker ps
sudo docker logs --tail 100 -f duck-chess-bot
```

### Scale Up the 24/7 Bot (`c7a.xlarge` → `c7a.2xlarge`)

1. Update `bot_instance_type = "c7a.2xlarge"` in `infra/terraform.tfvars` and run `terraform apply` (AWS stops, resizes, and restarts the instance in-place).
2. Re-run **Deploy Lichess Bot** via `workflow_dispatch` with `threads = 6`, `hash = 2048`.

### Cost Allocation Tag Tip

All DuckChess resources are tagged with `Project = "DuckChess"`. To break out DuckChess spend separately from existing workloads in AWS Cost Explorer, activate the `Project` user-defined cost allocation tag in **AWS Billing and Cost Management → Cost allocation tags**.

### Security Summary

- **Zero static AWS keys**: GitHub Actions uses short-lived OIDC tokens scoped strictly to `repo:trietvuive/DuckChess:*`.
- **Zero inbound ports**: Both `duckchess-bot-sg` and `duckchess-worker-sg` have no ingress rules; all management uses AWS SSM.
- **IMDSv2 enforced**: `http_tokens = "required"` with `http_put_response_hop_limit = 1` so containers cannot access host instance metadata credentials.
- **Least-privilege IAM**: GitHub Actions can pass only `duckchess-worker-role`, send SSM commands only to `Project=DuckChess` instances, and terminate only non-bot `Project=DuckChess` workers.
- **Encrypted storage**: All EBS root volumes (`gp3`), ECR images, S3 objects (SSE-S3 + TLS-only bucket policy), and SSM token (`SecureString`) are encrypted at rest.
