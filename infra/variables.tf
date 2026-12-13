variable "aws_region" {
  description = "AWS region to deploy DuckChess infrastructure into."
  type        = string
  default     = "us-east-1"
}

variable "project_tag" {
  description = "Value of the Project tag applied to all DuckChess AWS resources and used for IAM scoping."
  type        = string
  default     = "DuckChess"
}

variable "github_repo" {
  description = "GitHub repository in owner/name format allowed to assume the GitHub Actions OIDC role."
  type        = string
  default     = "trietvuive/DuckChess"
}

variable "create_oidc_provider" {
  description = "Create the GitHub Actions IAM OIDC provider in this AWS account. Set to false if https://token.actions.githubusercontent.com already exists in the account."
  type        = bool
  default     = true
}

variable "ecr_repository_name" {
  description = "Name of the Amazon ECR repository storing DuckChess Lichess bot Docker images."
  type        = string
  default     = "duckchess-bot"
}

variable "vpc_id" {
  description = "Optional VPC ID. When null, the account's default VPC in aws_region is used."
  type        = string
  default     = null
  nullable    = true
}

variable "subnet_id" {
  description = "Optional subnet ID for EC2 placement. When null, EC2 chooses an available default-VPC subnet automatically (recommended for multi-AZ Spot capacity)."
  type        = string
  default     = null
  nullable    = true
}

variable "associate_public_ip_address" {
  description = "Assign a public IPv4 address to DuckChess EC2 instances (required when using default public subnets without a NAT Gateway)."
  type        = bool
  default     = true
}

variable "bot_instance_type" {
  description = "EC2 instance type for the 24/7 Lichess bot (c7a.xlarge = 4 dedicated AMD Zen 4 vCPUs / 8 GiB RAM ~$148/mo; bump to c7a.2xlarge for 8 vCPUs / 16 GiB RAM)."
  type        = string
  default     = "c7a.xlarge"
}

variable "bot_root_volume_size_gb" {
  description = "Encrypted gp3 root EBS volume size in GiB for the 24/7 Lichess bot instance."
  type        = number
  default     = 30

  validation {
    condition     = var.bot_root_volume_size_gb >= 20 && var.bot_root_volume_size_gb <= 200
    error_message = "bot_root_volume_size_gb must be between 20 and 200 GiB."
  }
}

variable "sprt_instance_type" {
  description = "Default EC2 instance type for the ephemeral fastchess SPRT worker launch template (c7a.16xlarge = 64 AMD Zen 4 vCPUs)."
  type        = string
  default     = "c7a.16xlarge"
}

variable "sprt_root_volume_size_gb" {
  description = "Encrypted gp3 root EBS volume size in GiB for ephemeral SPRT workers."
  type        = number
  default     = 50

  validation {
    condition     = var.sprt_root_volume_size_gb >= 30 && var.sprt_root_volume_size_gb <= 500
    error_message = "sprt_root_volume_size_gb must be between 30 and 500 GiB."
  }
}

variable "train_instance_type" {
  description = "Default EC2 instance type for the ephemeral GPU NNUE training worker launch template (g6.2xlarge = NVIDIA L4 24 GiB VRAM, 8 vCPUs, 32 GiB RAM, 450 GB local NVMe; g5.2xlarge A10G is used as Spot fallback in workflows)."
  type        = string
  default     = "g6.2xlarge"
}

variable "train_root_volume_size_gb" {
  description = "Encrypted gp3 root EBS volume size in GiB for ephemeral GPU training workers (OS root + fallback storage; g6.2xlarge/g5.2xlarge store datasets, checkpoints, and Rust builds on the free 450 GB local NVMe instance store)."
  type        = number
  default     = 150

  validation {
    condition     = var.train_root_volume_size_gb >= 80 && var.train_root_volume_size_gb <= 1000
    error_message = "train_root_volume_size_gb must be between 80 and 1000 GiB."
  }
}

variable "log_retention_days" {
  description = "CloudWatch Logs retention period in days for /duckchess/bot and /duckchess/workers."
  type        = number
  default     = 30
}

variable "budget_alert_email" {
  description = "Email address to receive AWS Budgets cost alerts (50%, 80%, 100% actual and 100% forecasted). Leave empty to skip budget creation."
  type        = string
  default     = ""
}

variable "monthly_budget_usd" {
  description = "Monthly AWS account-wide cost budget limit in USD (string, e.g. \"1500\" covers ~$800 existing spend + up to $700 DuckChess headroom)."
  type        = string
  default     = "1500"

  validation {
    condition     = can(regex("^[0-9]+(\\.[0-9]+)?$", var.monthly_budget_usd))
    error_message = "monthly_budget_usd must be a non-negative numeric string (e.g. \"1500\")."
  }
}
