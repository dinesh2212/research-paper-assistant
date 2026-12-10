#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 (arm64 or x86_64) server for the demo.
# Run from the repository root on the server, after filling in .env.prod:
#
#   bash deploy/setup-server.sh
#
# It installs Docker from Docker's own apt repository, adds 2 GB of swap, keeps
# the DuckDNS name pointing at this server, and installs the automatic deploy timer
# (disabled until you enable it; see docs/DEPLOY_AWS.md).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO_DIR/.env.prod"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE. Copy deploy/env.prod.example to .env.prod and fill it in." >&2
  exit 1
fi
if grep -qE '=<[^>]*>' "$ENV_FILE"; then
  echo "Fill in every <...> value in .env.prod first:" >&2
  grep -nE '=<[^>]*>' "$ENV_FILE" | cut -d= -f1 >&2
  exit 1
fi
chmod 600 "$ENV_FILE"

value() { grep -E "^$1=" "$ENV_FILE" | tail -1 | cut -d= -f2-; }

echo "== Docker"
if ! command -v docker >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y ca-certificates curl git
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  # shellcheck source=/dev/null
  codename="$(. /etc/os-release && echo "$VERSION_CODENAME")"
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $codename stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo usermod -aG docker "$USER"
fi

echo "== Swap (builds and the reranker need headroom on a 4 GB server)"
swap_state="$(swapon --show)"
if ! grep -q /swapfile <<< "$swap_state"; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "== DuckDNS: point $(value DUCKDNS_DOMAIN).duckdns.org at this server every 5 minutes"
duck_domain="$(value DUCKDNS_DOMAIN)"
duck_token="$(value DUCKDNS_TOKEN)"
sudo install -m 700 -d /opt/duckdns
sudo tee /opt/duckdns/update.sh >/dev/null <<EOF
#!/bin/sh
curl -fsS --max-time 20 "https://www.duckdns.org/update?domains=$duck_domain&token=$duck_token&ip=" -o /opt/duckdns/last.txt
EOF
sudo chmod 700 /opt/duckdns/update.sh
echo "*/5 * * * * root /opt/duckdns/update.sh" | sudo tee /etc/cron.d/duckdns >/dev/null
sudo chmod 600 /etc/cron.d/duckdns
sudo /opt/duckdns/update.sh
echo "DuckDNS replied: $(sudo cat /opt/duckdns/last.txt)"

echo "== Automatic deploys (installed, not enabled)"
sudo tee /etc/systemd/system/rpa-deploy.service >/dev/null <<EOF
[Unit]
Description=Deploy the Research Paper Assistant when its branch has a new green commit
After=docker.service network-online.target

[Service]
Type=oneshot
User=$USER
WorkingDirectory=$REPO_DIR
ExecStart=/usr/bin/env bash $REPO_DIR/deploy/auto-deploy.sh
EOF
sudo tee /etc/systemd/system/rpa-deploy.timer >/dev/null <<EOF
[Unit]
Description=Check for a new deploy every 5 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
EOF
sudo systemctl daemon-reload

echo
echo "Done. Log out and back in (so the docker group applies), then run:"
echo "  bash deploy/deploy.sh"
