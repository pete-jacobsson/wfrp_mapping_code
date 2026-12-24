#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 0. Ensure mounted auth/config volumes are writable by the container user
for dir in "$HOME/.grok" "$HOME/.gemini"; do
    if [ -d "$dir" ] && [ ! -w "$dir" ]; then
        sudo chown -R "$(id -u):$(id -g)" "$dir"
    fi
done

# 1. Ensure uv is installed and on PATH
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# 2. Create/sync .venv with project + dev dependencies from uv.lock
echo "Syncing .venv with uv..."
uv sync --frozen --extra dev

# 3. Register the .venv Jupyter kernel for notebooks
PY_VER="$(".venv/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "Registering Jupyter kernel: wfrp-mapping-code (${PY_VER})..."
.venv/bin/python -m ipykernel install --user \
    --name wfrp-mapping-code \
    --display-name "wfrp-mapping-code (${PY_VER})"

# 4. Install Grok build TUI
echo "Installing Grok build TUI..."
curl -fsSL https://x.ai/cli/unified/install.sh | bash

# 5. Verify environment
echo "Verifying setup..."
uv --version
.venv/bin/python --version
.venv/bin/pytest --version
.venv/bin/ruff --version
.venv/bin/mypy --version

echo "Done. Activate the environment with: source .venv/bin/activate"
