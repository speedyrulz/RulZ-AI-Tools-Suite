#!/bin/bash
# Builds the SaladCloud image of RulZ AI Trainer as smoke:test and tries it, for trainer-salad-image.yml.
set -euo pipefail
cd apps/RulzTrainer
# The image is about 14 GB unpacked, and is there twice (in the builder's cache and in docker).
sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL
df -h /
# The layer with the packages comes from the last release while requirements.txt and the installer stay the same, so a new
# version adds only the layer with the code, for the registry and for SaladCloud's nodes alike.
docker buildx create --use --driver docker-container
docker buildx build -f Dockerfile.salad -t smoke:test --load --provenance=false \
  --cache-from "type=registry,ref=$IMAGE:latest" --cache-to type=inline .
python3 scripts/salad/smoke_test.py smoke:test
