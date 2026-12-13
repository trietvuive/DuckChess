# ------------------------------------------------------------------------------
# Ubuntu 24.04 LTS x86_64 AMI (Canonical SSM public parameter)
# ------------------------------------------------------------------------------

data "aws_ssm_parameter" "ubuntu_2404_ami" {
  name = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
}

# ------------------------------------------------------------------------------
# 24/7 Lichess Bot EC2 Instance (Zero inbound ports, SSM-managed)
# ------------------------------------------------------------------------------

resource "aws_instance" "bot" {
  ami                         = data.aws_ssm_parameter.ubuntu_2404_ami.value
  instance_type               = var.bot_instance_type
  iam_instance_profile        = aws_iam_instance_profile.bot.name
  vpc_security_group_ids      = [aws_security_group.bot.id]
  subnet_id                   = var.subnet_id
  associate_public_ip_address = var.associate_public_ip_address
  ebs_optimized               = true
  monitoring                  = false
  user_data_replace_on_change = false

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.bot_root_volume_size_gb
    encrypted             = true
    delete_on_termination = true
  }

  user_data = <<-EOF
    #!/usr/bin/env bash
    set -euo pipefail
    export DEBIAN_FRONTEND=noninteractive

    # Wait for apt/dpkg locks during initial cloud-init boot and install Docker + tools
    apt-get -o DPkg::Lock::Timeout=120 update -y
    apt-get -o DPkg::Lock::Timeout=120 install -y --no-install-recommends \
      ca-certificates \
      curl \
      docker.io \
      jq \
      unzip

    # Install AWS CLI v2 for ECR login and SSM parameter fetch during deploys
    if ! command -v aws >/dev/null 2>&1; then
      tmpdir="$(mktemp -d)"
      curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "$tmpdir/awscliv2.zip"
      unzip -q "$tmpdir/awscliv2.zip" -d "$tmpdir"
      "$tmpdir/aws/install" --update
      rm -rf "$tmpdir"
    fi

    # Configure Docker log rotation (json-file with 20m x 5 cap, compatible with
    # deploy-bot.yml --log-opt flags; /duckchess/bot CloudWatch log group and IAM
    # permissions are also provisioned if opting into --log-driver=awslogs).
    mkdir -p /etc/docker
    cat <<'JSON' > /etc/docker/daemon.json
    {
      "log-driver": "json-file",
      "log-opts": {
        "max-size": "20m",
        "max-file": "5"
      },
      "live-restore": true
    }
    JSON

    systemctl enable docker
    systemctl restart docker

    # Ensure AWS SSM Agent is enabled and running
    if systemctl list-unit-files | grep -q "snap.amazon-ssm-agent.amazon-ssm-agent.service"; then
      systemctl enable --now snap.amazon-ssm-agent.amazon-ssm-agent.service
    fi
  EOF

  tags = {
    Name    = "duckchess-lichess-bot"
    Project = var.project_tag
    Role    = "lichess-bot"
  }

  # Prevent routine `terraform apply` from replacing the live 24/7 bot when
  # Canonical publishes a newer Ubuntu 24.04 AMI. Use `terraform apply -replace=aws_instance.bot`
  # to intentionally refresh the OS image.
  lifecycle {
    ignore_changes = [ami]
  }
}
