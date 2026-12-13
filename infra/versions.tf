terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project    = var.project_tag
      ManagedBy  = "Terraform"
      Repository = var.github_repo
    }
  }
}

data "aws_caller_identity" "current" {}

data "aws_partition" "current" {}
