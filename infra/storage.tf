# ------------------------------------------------------------------------------
# Amazon ECR Repository (duckchess-bot)
# ------------------------------------------------------------------------------

resource "aws_ecr_repository" "bot" {
  name                 = var.ecr_repository_name
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "AES256"
  }
}

resource "aws_ecr_lifecycle_policy" "bot" {
  repository = aws_ecr_repository.bot.name

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Expire untagged images older than 7 days"
        selection = {
          tagStatus   = "untagged"
          countType   = "sinceImagePushed"
          countUnit   = "days"
          countNumber = 7
        }
        action = {
          type = "expire"
        }
      },
      {
        rulePriority = 2
        description  = "Keep only the last 10 images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 10
        }
        action = {
          type = "expire"
        }
      },
    ]
  })
}

# ------------------------------------------------------------------------------
# Amazon S3 Artifacts Bucket (duckchess-artifacts-<account>-<region>)
# ------------------------------------------------------------------------------

resource "aws_s3_bucket" "artifacts" {
  bucket = "duckchess-artifacts-${data.aws_caller_identity.current.account_id}-${var.aws_region}"
}

resource "aws_s3_bucket_ownership_controls" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_policy" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "DenyInsecureTransport"
        Effect    = "Deny"
        Principal = "*"
        Action    = "s3:*"
        Resource = [
          aws_s3_bucket.artifacts.arn,
          "${aws_s3_bucket.artifacts.arn}/*",
        ]
        Condition = {
          Bool = {
            "aws:SecureTransport" = "false"
          }
        }
      }
    ]
  })

  depends_on = [aws_s3_bucket_public_access_block.artifacts]
}

resource "aws_s3_bucket_lifecycle_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  # Expire ephemeral SPRT logs after 30 days.
  rule {
    id     = "expire-sprt-logs"
    status = "Enabled"

    filter {
      prefix = "sprt-logs/"
    }

    expiration {
      days = 30
    }
  }

  # Expire intermediate NNUE training checkpoints after 60 days.
  # datasets/, books/, and models/ have no expiration rule and are retained.
  rule {
    id     = "expire-checkpoints"
    status = "Enabled"

    filter {
      prefix = "checkpoints/"
    }

    expiration {
      days = 60
    }
  }

  # Clean up aborted/interrupted multipart uploads (e.g. large binpack datasets).
  rule {
    id     = "abort-incomplete-multipart"
    status = "Enabled"

    filter {}

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}

# ------------------------------------------------------------------------------
# SSM Parameter Store Secret for Lichess Bot Token
# ------------------------------------------------------------------------------

resource "aws_ssm_parameter" "lichess_token" {
  name        = "/duckchess/lichess-token"
  description = "Lichess API bot token for DuckChess (update out-of-band via aws ssm put-parameter --overwrite)."
  type        = "SecureString"
  value       = "REPLACE_ME"

  lifecycle {
    ignore_changes = [value]
  }
}

# ------------------------------------------------------------------------------
# CloudWatch Log Groups
# ------------------------------------------------------------------------------

resource "aws_cloudwatch_log_group" "bot" {
  name              = "/duckchess/bot"
  retention_in_days = var.log_retention_days
}

resource "aws_cloudwatch_log_group" "workers" {
  name              = "/duckchess/workers"
  retention_in_days = var.log_retention_days
}
