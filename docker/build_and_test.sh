#!/usr/bin/env bash
# Builds the REFINA image, runs the test suite and the CLI --help inside it, prints the image size.
# Exits non-zero if any step fails. Run from anywhere; it moves to the repo root first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

IMAGE="${IMAGE:-refina:local}"

echo "== build $IMAGE"
docker build -t "$IMAGE" .

echo "== pytest -q"
docker run --rm --entrypoint pytest "$IMAGE" -q

echo "== refina --help"
docker run --rm "$IMAGE" --help

echo "== image size"
docker image inspect "$IMAGE" --format '{{.Size}} bytes'
docker images "$IMAGE" --format '{{.Repository}}:{{.Tag}}  {{.Size}}'
