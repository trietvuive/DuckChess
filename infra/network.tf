# ------------------------------------------------------------------------------
# VPC Resolution (uses default VPC unless var.vpc_id is explicitly provided)
# ------------------------------------------------------------------------------

data "aws_vpc" "default" {
  count   = var.vpc_id == null ? 1 : 0
  default = true
}

locals {
  vpc_id = var.vpc_id != null ? var.vpc_id : data.aws_vpc.default[0].id
}

# ------------------------------------------------------------------------------
# Security Group: 24/7 Lichess Bot (Zero inbound ports; SSM-managed)
# ------------------------------------------------------------------------------

resource "aws_security_group" "bot" {
  name        = "duckchess-bot-sg"
  description = "Zero-inbound security group for DuckChess 24/7 Lichess bot (managed strictly via AWS SSM)"
  vpc_id      = local.vpc_id

  tags = {
    Name = "duckchess-bot-sg"
    Role = "lichess-bot"
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_vpc_security_group_egress_rule" "bot_all_ipv4" {
  security_group_id = aws_security_group.bot.id
  description       = "Allow all outbound IPv4 traffic (Lichess API, ECR, SSM, CloudWatch, OS updates)"
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

# ------------------------------------------------------------------------------
# Security Group: Ephemeral SPRT & GPU Training Workers (Zero inbound ports)
# ------------------------------------------------------------------------------

resource "aws_security_group" "worker" {
  name        = "duckchess-worker-sg"
  description = "Zero-inbound security group for DuckChess ephemeral SPRT and GPU training workers"
  vpc_id      = local.vpc_id

  tags = {
    Name = "duckchess-worker-sg"
    Role = "worker"
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_vpc_security_group_egress_rule" "worker_all_ipv4" {
  security_group_id = aws_security_group.worker.id
  description       = "Allow all outbound IPv4 traffic (GitHub, Rust/crates.io, S3, SSM, datasets)"
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}
