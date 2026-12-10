#!/bin/sh
# Build the extension from this checkout and install it into VS Code, replacing any installed copy.
# Usage: sh vscode/scripts/install.sh
set -eu
cd "$(dirname "$0")/.."

if command -v code >/dev/null 2>&1; then
  code=code
elif [ -x "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" ]; then
  code="/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"
else
  echo "Cannot find the 'code' command. In VS Code, run 'Shell Command: Install 'code' command in PATH'." >&2
  exit 1
fi

sh scripts/package.sh
version=$(node -p "require('./package.json').version")
"$code" --install-extension "tensor-shapes-$version.vsix" --force
echo "Installed. In VS Code, run 'Developer: Reload Window' to use the new version."
