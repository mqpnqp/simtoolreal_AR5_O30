#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
root=$PWD
name=ar5_o30_epoch_071950_rank0.pth
path=checkpoints/$name
repo=${GITHUB_REPO:-mqpnqp/simtoolreal_AR5_O30}
tag=${RELEASE_TAG:-v1.0}
url=${CHECKPOINT_URL:-https://github.com/$repo/releases/download/$tag/$name}
if command -v sha256sum >/dev/null; then
  check=(sha256sum -c)
else
  check=(shasum -a 256 -c)
fi
if [[ -e "$path" ]]; then
  "${check[@]}" checkpoints/SHA256SUMS
  exit 0
fi
tmp=$(mktemp -d "$root/checkpoints/.download.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/checkpoints"
curl --fail --location --retry 3 --output "$tmp/$path" "$url"
(cd "$tmp" && "${check[@]}" "$root/checkpoints/SHA256SUMS")
mv -- "$tmp/$path" "$path"
"${check[@]}" checkpoints/SHA256SUMS
