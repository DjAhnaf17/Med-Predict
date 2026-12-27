#!/bin/sh
set -eu
# Run from repository root, after exporting into a clean staging directory.
dest=${1:?Provide the export directory}
test -s "$dest/assets/references.json"
mkdir -p "$dest/data/processed"
cp deployment/index.py "$dest/app.py"
cp deployment/requirements.txt "$dest/"
cp data/processed/rag_chunks.json "$dest/data/processed/"
for src in backend/*.py backend/*/*.py; do
  mkdir -p "$dest/$(dirname "$src")"
  cp "$src" "$dest/$src"
done
printf '%s\n' '3.12' > "$dest/.python-version"
