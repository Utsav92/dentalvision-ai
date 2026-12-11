#!/bin/sh
# Reproducible setup for Apple Silicon macOS (needs uv: https://docs.astral.sh/uv/).
set -e
cd "$(dirname "$0")/.."
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import torch; assert torch.backends.mps.is_available(), 'MPS unavailable'"
echo "setup complete"
