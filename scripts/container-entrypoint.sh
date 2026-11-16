#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -eq 0 ]]; then
  set -- --config /opt/mango/configs/serving/docker.toml
fi
exec mango-serve "$@"
