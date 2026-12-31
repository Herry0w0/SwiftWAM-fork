#!/usr/bin/env bash
# Package the zero-torch Galbot G1 SwiftWAM client (<60 KB) for one-command transfer to the robot host.
#
# Usage:
#   bash scripts/deploy/pack_robot_client.sh [output_tar_gz]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT="${1:-/mnt/data3/jiangxirui/swiftwam_galbot_g1_client.tar.gz}"

mkdir -p "$(dirname "${OUT}")"
tar -czf "${OUT}" -C "${REPO_ROOT}" \
    deploy/__init__.py \
    deploy/galbot_g1/__init__.py \
    deploy/galbot_g1/protocol.py \
    deploy/galbot_g1/robot.py \
    deploy/galbot_g1/client.py \
    deploy/galbot_g1/README.md \
    scripts/deploy/swiftwam_g1_client.sh

echo "[Packed] ${OUT} ($(du -h "${OUT}" | awk '{print $1}'))"
echo "Copy to robot and extract:"
echo "  scp ${OUT} galbot@<ROBOT_IP>:/home/galbot/jiangxirui/"
echo "  ssh galbot@<ROBOT_IP> 'mkdir -p /home/galbot/jiangxirui/SwiftWAM-client && tar -xzf /home/galbot/jiangxirui/$(basename "${OUT}") -C /home/galbot/jiangxirui/SwiftWAM-client'"
