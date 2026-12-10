#!/bin/sh
# Bundle the Python analyzer into the extension and build tensor-shapes-<version>.vsix.
set -eu
cd "$(dirname "$0")/.."
rm -rf python
mkdir -p python
cp -r ../src/tensorshapes python/tensorshapes
find python -name __pycache__ -type d -prune -exec rm -rf {} +
npx --yes @vscode/vsce@3 package --allow-missing-repository --skip-license --allow-star-activation
