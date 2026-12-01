#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,12), "Validated GPU runtime requires Python 3.12; activate its environment first"'
"$PYTHON_BIN" -m pip install -r "$PACKAGE_ROOT/requirements.txt"
"$PYTHON_BIN" -m pip install "$PACKAGE_ROOT/third_party/sam3-0.1.0-py3-none-any.whl"
"$PYTHON_BIN" -m pip install "$PACKAGE_ROOT"
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "CUDA is not available"'
echo 'Dependencies installed. Configure model paths in configs/models.json.'
