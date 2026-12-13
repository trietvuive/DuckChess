output "aws_region" {
  description = "AWS region where DuckChess infrastructure is deployed."
  value       = var.aws_region
}

output "github_actions_role_arn" {
  description = "ARN of the IAM role assumed by GitHub Actions via OIDC (set as GitHub repo variable AWS_ROLE_ARN)."
  value       = aws_iam_role.github_actions.arn
}

output "ecr_repository_url" {
  description = "Full URI of the DuckChess bot ECR repository."
  value       = aws_ecr_repository.bot.repository_url
}

output "ecr_repository_name" {
  description = "Name of the DuckChess bot ECR repository (set as GitHub repo variable AWS_ECR_REPOSITORY)."
  value       = aws_ecr_repository.bot.name
}

output "artifacts_bucket_name" {
  description = "Name of the S3 bucket for DuckChess books, datasets, SPRT logs, checkpoints, and trained models (set as GitHub repo variable AWS_ARTIFACTS_BUCKET)."
  value       = aws_s3_bucket.artifacts.bucket
}

output "lichess_token_ssm_parameter_name" {
  description = "SSM Parameter Store path holding the Lichess API bot token (SecureString)."
  value       = aws_ssm_parameter.lichess_token.name
}

output "bot_instance_id" {
  description = "EC2 instance ID of the 24/7 DuckChess Lichess bot (connect via `aws ssm start-session --target <id>`)."
  value       = aws_instance.bot.id
}

output "bot_instance_type" {
  description = "Configured EC2 instance type of the 24/7 DuckChess Lichess bot."
  value       = aws_instance.bot.instance_type
}

output "sprt_launch_template_name" {
  description = "EC2 Launch Template name for ephemeral 64-vCPU fastchess SPRT workers."
  value       = aws_launch_template.sprt.name
}

output "sprt_launch_template_id" {
  description = "EC2 Launch Template ID for ephemeral 64-vCPU fastchess SPRT workers."
  value       = aws_launch_template.sprt.id
}

output "train_launch_template_name" {
  description = "EC2 Launch Template name for ephemeral GPU NNUE training workers."
  value       = aws_launch_template.train.name
}

output "train_launch_template_id" {
  description = "EC2 Launch Template ID for ephemeral GPU NNUE training workers."
  value       = aws_launch_template.train.id
}

output "github_repository_variables" {
  description = "Exact GitHub Actions repository variables (Settings -> Secrets and variables -> Actions -> Variables) to configure."
  value = {
    AWS_ROLE_ARN         = aws_iam_role.github_actions.arn
    AWS_REGION           = var.aws_region
    AWS_ECR_REPOSITORY   = aws_ecr_repository.bot.name
    AWS_ARTIFACTS_BUCKET = aws_s3_bucket.artifacts.bucket
  }
}
