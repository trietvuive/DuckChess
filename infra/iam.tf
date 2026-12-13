locals {
  account_id = data.aws_caller_identity.current.account_id
  partition  = data.aws_partition.current.partition

  github_oidc_provider_arn = (
    var.create_oidc_provider
    ? aws_iam_openid_connect_provider.github[0].arn
    : data.aws_iam_openid_connect_provider.github[0].arn
  )
}

# ------------------------------------------------------------------------------
# GitHub Actions OIDC Provider (create or reference existing)
# ------------------------------------------------------------------------------

resource "aws_iam_openid_connect_provider" "github" {
  count = var.create_oidc_provider ? 1 : 0

  url             = "https://token.actions.githubusercontent.com"
  client_id_list  = ["sts.amazonaws.com"]
  thumbprint_list = [
    "6938fd4d98bab03faadb97b34396831e3780aea1",
    "1c58a3a8518e8759bf075b76b750d4f2df264fcd",
  ]
}

data "aws_iam_openid_connect_provider" "github" {
  count = var.create_oidc_provider ? 0 : 1

  url = "https://token.actions.githubusercontent.com"
}

# ------------------------------------------------------------------------------
# GitHub Actions OIDC IAM Role (duckchess-github-actions)
# ------------------------------------------------------------------------------

resource "aws_iam_role" "github_actions" {
  name        = "duckchess-github-actions"
  description = "OIDC role assumed by GitHub Actions workflows in ${var.github_repo} for DuckChess bot deploys, SPRT, and GPU training."

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "GitHubActionsOIDC"
        Effect = "Allow"
        Principal = {
          Federated = local.github_oidc_provider_arn
        }
        Action = "sts:AssumeRoleWithWebIdentity"
        Condition = {
          StringEquals = {
            "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          }
          StringLike = {
            "token.actions.githubusercontent.com:sub" = "repo:${var.github_repo}:*"
          }
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "github_actions" {
  name = "duckchess-github-actions-policy"
  role = aws_iam_role.github_actions.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ECRAuth"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = "*"
      },
      {
        Sid    = "ECRPushPullBotImage"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
          "ecr:CompleteLayerUpload",
          "ecr:InitiateLayerUpload",
          "ecr:PutImage",
          "ecr:UploadLayerPart",
          "ecr:DescribeRepositories",
          "ecr:DescribeImages",
        ]
        Resource = [aws_ecr_repository.bot.arn]
      },
      {
        Sid    = "SSMSendCommandDocument"
        Effect = "Allow"
        Action = ["ssm:SendCommand"]
        Resource = [
          "arn:${local.partition}:ssm:${var.aws_region}::document/AWS-RunShellScript",
        ]
      },
      {
        Sid    = "SSMSendCommandDuckChessInstances"
        Effect = "Allow"
        Action = ["ssm:SendCommand"]
        Resource = [
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:instance/*",
        ]
        Condition = {
          StringEquals = {
            "ssm:resourceTag/Project" = var.project_tag
          }
        }
      },
      {
        Sid    = "SSMReadAndCancelCommands"
        Effect = "Allow"
        Action = [
          "ssm:GetCommandInvocation",
          "ssm:ListCommandInvocations",
          "ssm:ListCommands",
          "ssm:DescribeInstanceInformation",
          "ssm:CancelCommand",
        ]
        Resource = "*"
      },
      {
        Sid    = "EC2DescribeReadOnly"
        Effect = "Allow"
        Action = [
          "ec2:DescribeInstances",
          "ec2:DescribeInstanceStatus",
          "ec2:DescribeLaunchTemplates",
          "ec2:DescribeLaunchTemplateVersions",
          "ec2:DescribeSubnets",
          "ec2:DescribeSecurityGroups",
          "ec2:DescribeSpotInstanceRequests",
          "ec2:DescribeTags",
        ]
        Resource = "*"
      },
      {
        Sid    = "EC2RunInstancesTaggedProject"
        Effect = "Allow"
        Action = ["ec2:RunInstances"]
        Resource = [
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:instance/*",
        ]
        Condition = {
          StringEquals = {
            "aws:RequestTag/Project" = var.project_tag
          }
        }
      },
      {
        Sid    = "EC2RunInstancesAllowedTemplatesAndResources"
        Effect = "Allow"
        Action = ["ec2:RunInstances"]
        Resource = [
          aws_launch_template.sprt.arn,
          aws_launch_template.train.arn,
          aws_security_group.worker.arn,
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:volume/*",
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:subnet/*",
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:network-interface/*",
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:spot-instances-request/*",
          "arn:${local.partition}:ec2:${var.aws_region}::image/*",
        ]
      },
      {
        Sid    = "EC2CreateTagsOnRunInstances"
        Effect = "Allow"
        Action = ["ec2:CreateTags"]
        Resource = [
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:instance/*",
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:volume/*",
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:network-interface/*",
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:spot-instances-request/*",
        ]
        Condition = {
          StringEquals = {
            "ec2:CreateAction" = "RunInstances"
          }
        }
      },
      {
        Sid    = "EC2CreateTagsOnDuckChessInstances"
        Effect = "Allow"
        Action = ["ec2:CreateTags"]
        Resource = [
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:instance/*",
        ]
        Condition = {
          StringEquals = {
            "ec2:ResourceTag/Project" = var.project_tag
          }
        }
      },
      {
        Sid    = "EC2TerminateDuckChessWorkers"
        Effect = "Allow"
        Action = ["ec2:TerminateInstances"]
        Resource = [
          "arn:${local.partition}:ec2:${var.aws_region}:${local.account_id}:instance/*",
        ]
        Condition = {
          StringEquals = {
            "ec2:ResourceTag/Project" = var.project_tag
          }
          StringNotEqualsIfExists = {
            "ec2:ResourceTag/Role" = "lichess-bot"
          }
        }
      },
      {
        Sid      = "PassOnlyWorkerRoleToEC2"
        Effect   = "Allow"
        Action   = ["iam:PassRole"]
        Resource = [aws_iam_role.worker.arn]
        Condition = {
          StringEquals = {
            "iam:PassedToService" = "ec2.amazonaws.com"
          }
        }
      },
      {
        Sid    = "CreateEC2SpotServiceLinkedRoleIfMissing"
        Effect = "Allow"
        Action = ["iam:CreateServiceLinkedRole"]
        Resource = [
          "arn:${local.partition}:iam::${local.account_id}:role/aws-service-role/spot.amazonaws.com/AWSServiceRoleForEC2Spot",
        ]
        Condition = {
          StringEquals = {
            "iam:AWSServiceName" = "spot.amazonaws.com"
          }
        }
      },
      {
        Sid    = "S3ArtifactsBucketMetadata"
        Effect = "Allow"
        Action = [
          "s3:ListBucket",
          "s3:GetBucketLocation",
        ]
        Resource = [aws_s3_bucket.artifacts.arn]
      },
      {
        Sid    = "S3ArtifactsBucketObjects"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts",
        ]
        Resource = ["${aws_s3_bucket.artifacts.arn}/*"]
      },
    ]
  })
}

# ------------------------------------------------------------------------------
# 24/7 Lichess Bot EC2 IAM Role & Instance Profile (duckchess-bot-profile)
# ------------------------------------------------------------------------------

resource "aws_iam_role" "bot" {
  name        = "duckchess-bot-role"
  description = "IAM role for the 24/7 DuckChess Lichess bot EC2 instance."

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "EC2AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
        Action = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "bot_ssm_core" {
  role       = aws_iam_role.bot.name
  policy_arn = "arn:${local.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "bot" {
  name = "duckchess-bot-policy"
  role = aws_iam_role.bot.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ECRAuth"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = "*"
      },
      {
        Sid    = "ECRPullBotImage"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
        ]
        Resource = [aws_ecr_repository.bot.arn]
      },
      {
        Sid    = "SSMReadLichessToken"
        Effect = "Allow"
        Action = [
          "ssm:GetParameter",
          "ssm:GetParameters",
        ]
        Resource = [aws_ssm_parameter.lichess_token.arn]
      },
      {
        Sid    = "KMSDecryptLichessTokenViaSSM"
        Effect = "Allow"
        Action = ["kms:Decrypt"]
        Resource = [
          "arn:${local.partition}:kms:${var.aws_region}:${local.account_id}:key/*",
        ]
        Condition = {
          StringEquals = {
            "kms:ViaService" = "ssm.${var.aws_region}.amazonaws.com"
          }
        }
      },
      {
        Sid    = "CloudWatchLogsBotWrite"
        Effect = "Allow"
        Action = [
          "logs:CreateLogStream",
          "logs:PutLogEvents",
          "logs:DescribeLogStreams",
          "logs:DescribeLogGroups",
        ]
        Resource = [
          aws_cloudwatch_log_group.bot.arn,
          "${aws_cloudwatch_log_group.bot.arn}:*",
        ]
      },
    ]
  })
}

resource "aws_iam_instance_profile" "bot" {
  name = "duckchess-bot-profile"
  role = aws_iam_role.bot.name
}

# ------------------------------------------------------------------------------
# Ephemeral Worker EC2 IAM Role & Instance Profile (duckchess-worker-profile)
# ------------------------------------------------------------------------------

resource "aws_iam_role" "worker" {
  name        = "duckchess-worker-role"
  description = "IAM role for ephemeral DuckChess SPRT and GPU NNUE training EC2 workers."

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "EC2AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
        Action = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "worker_ssm_core" {
  role       = aws_iam_role.worker.name
  policy_arn = "arn:${local.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "worker" {
  name = "duckchess-worker-policy"
  role = aws_iam_role.worker.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "S3ArtifactsBucketMetadata"
        Effect = "Allow"
        Action = [
          "s3:ListBucket",
          "s3:GetBucketLocation",
        ]
        Resource = [aws_s3_bucket.artifacts.arn]
      },
      {
        Sid    = "S3ArtifactsBucketObjects"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts",
        ]
        Resource = ["${aws_s3_bucket.artifacts.arn}/*"]
      },
      {
        Sid    = "CloudWatchLogsWorkersWrite"
        Effect = "Allow"
        Action = [
          "logs:CreateLogStream",
          "logs:PutLogEvents",
          "logs:DescribeLogStreams",
          "logs:DescribeLogGroups",
        ]
        Resource = [
          aws_cloudwatch_log_group.workers.arn,
          "${aws_cloudwatch_log_group.workers.arn}:*",
        ]
      },
    ]
  })
}

resource "aws_iam_instance_profile" "worker" {
  name = "duckchess-worker-profile"
  role = aws_iam_role.worker.name
}
