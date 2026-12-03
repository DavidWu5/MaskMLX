#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd -P)"
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo "Apple Silicon macOS required"; exit 1; }
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
for cmd in uv git swiftc exiftool; do
  command -v "$cmd" >/dev/null || { echo "Missing $cmd. See README.md."; exit 1; }
done
SAM_COMMIT=9eacae749049e2b864fe63f90f3dd17c689bee03
if [[ ! -d sam3-src/.git ]]; then
  git clone https://github.com/Deekshith-Dade/mlx_sam3.git sam3-src
fi
git -C sam3-src checkout --detach "$SAM_COMMIT"
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e ./sam3-src
swiftc -O MatchPicker.swift -o matchpicker
swiftc -O QuickKey.swift -o quickkey
swiftc -O Lifecycle.swift -o lifecycle
mkdir -p run
.venv/bin/python - <<'PYTHON'
from pathlib import Path
import shutil
root=Path.cwd()
plugin=root/'MaskMLX.lrplugin'
# Lua quoted strings escape backslashes and double quotes.
value=str(root).replace('\\','\\\\').replace('"','\\"').replace('\n','\\n').replace('\r','\\r')
(plugin/'Root.lua').write_text('return "'+value+'"\n')
destination=Path.home()/'Library/Application Support/Adobe/Lightroom/Modules/MaskMLX.lrplugin'
if destination.exists():
    raise SystemExit('An installed MaskMLX plugin already exists. Back it up/remove it through Plug-in Manager before installing this copy. The working installation has not been overwritten.')
destination.parent.mkdir(parents=True,exist_ok=True)
shutil.copytree(plugin,destination)
print('Installed:', destination)
PYTHON
printf 'Installation completed. Models start only on request. See README for the keyboard shortcut.\n'
