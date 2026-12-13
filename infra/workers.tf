# ------------------------------------------------------------------------------
# AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)
# ------------------------------------------------------------------------------

data "aws_ssm_parameter" "dlami_gpu_ubuntu_2204" {
  name = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
}

# ------------------------------------------------------------------------------
# Launch Template 1: Ephemeral 64-vCPU Fastchess SPRT Worker
# ------------------------------------------------------------------------------

resource "aws_launch_template" "sprt" {
  name                                 = "duckchess-sprt-worker"
  description                          = "Ephemeral AMD Zen 4 CPU worker for DuckChess fastchess SPRT runs"
  image_id                             = data.aws_ssm_parameter.ubuntu_2404_ami.value
  instance_type                        = var.sprt_instance_type
  instance_initiated_shutdown_behavior = "terminate"
  ebs_optimized                        = "true"
  update_default_version               = true

  iam_instance_profile {
    arn = aws_iam_instance_profile.worker.arn
  }

  # When var.subnet_id is null, omit network_interfaces so EC2 can pick any default-VPC
  # AZ with available Spot/On-Demand capacity while attaching duckchess-worker-sg.
  vpc_security_group_ids = var.subnet_id == null ? [aws_security_group.worker.id] : null

  dynamic "network_interfaces" {
    for_each = var.subnet_id != null ? [1] : []
    content {
      associate_public_ip_address = var.associate_public_ip_address ? "true" : "false"
      subnet_id                   = var.subnet_id
      security_groups             = [aws_security_group.worker.id]
    }
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  block_device_mappings {
    device_name = "/dev/sda1"

    ebs {
      volume_size           = var.sprt_root_volume_size_gb
      volume_type           = "gp3"
      encrypted             = "true"
      delete_on_termination = "true"
    }
  }

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name      = "duckchess-sprt-worker"
      Project   = var.project_tag
      Role      = "sprt-worker"
      ManagedBy = "Terraform"
    }
  }

  tag_specifications {
    resource_type = "volume"
    tags = {
      Name      = "duckchess-sprt-worker-root"
      Project   = var.project_tag
      Role      = "sprt-worker"
      ManagedBy = "Terraform"
    }
  }

  tags = {
    Name = "duckchess-sprt-worker"
    Role = "sprt-worker"
  }
}

# ------------------------------------------------------------------------------
# Launch Template 2: Ephemeral NVIDIA L4 / A10G GPU NNUE Training Worker
# ------------------------------------------------------------------------------

resource "aws_launch_template" "train" {
  name                                 = "duckchess-train-worker"
  description                          = "Ephemeral NVIDIA GPU worker (default g6.2xlarge L4, g5.2xlarge A10G fallback) for DuckChess CUDA NNUE training"
  image_id                             = data.aws_ssm_parameter.dlami_gpu_ubuntu_2204.value
  instance_type                        = var.train_instance_type
  instance_initiated_shutdown_behavior = "terminate"
  ebs_optimized                        = "true"
  update_default_version               = true

  iam_instance_profile {
    arn = aws_iam_instance_profile.worker.arn
  }

  vpc_security_group_ids = var.subnet_id == null ? [aws_security_group.worker.id] : null

  dynamic "network_interfaces" {
    for_each = var.subnet_id != null ? [1] : []
    content {
      associate_public_ip_address = var.associate_public_ip_address ? "true" : "false"
      subnet_id                   = var.subnet_id
      security_groups             = [aws_security_group.worker.id]
    }
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  block_device_mappings {
    device_name = "/dev/sda1"

    ebs {
      volume_size           = var.train_root_volume_size_gb
      volume_type           = "gp3"
      encrypted             = "true"
      delete_on_termination = "true"
    }
  }

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name      = "duckchess-train-worker"
      Project   = var.project_tag
      Role      = "train-worker"
      ManagedBy = "Terraform"
    }
  }

  tag_specifications {
    resource_type = "volume"
    tags = {
      Name      = "duckchess-train-worker-root"
      Project   = var.project_tag
      Role      = "train-worker"
      ManagedBy = "Terraform"
    }
  }

  tags = {
    Name = "duckchess-train-worker"
    Role = "train-worker"
  }
}
