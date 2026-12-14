#!/bin/bash
# Prints, as markdown, the compressed linux/amd64 size of a pushed image.

set -e -o pipefail

image="$1"

manifest=$(docker buildx imagetools inspect "${image}" --raw)
platform_digest=$(
    jq -r '.manifests[]? | select(.platform.architecture == "amd64") | .digest' <<< "${manifest}"
)
if [ -n "${platform_digest}" ]; then
    manifest=$(docker buildx imagetools inspect "${image%:*}@${platform_digest}" --raw)
fi

size_mb=$(jq '[.layers[].size] | add / 1000000 | round' <<< "${manifest}")
echo "\`${image}\` (linux/amd64): ${size_mb} MB compressed"
