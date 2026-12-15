#!/usr/bin/env bash
# Fetch a pinned official backbone checkout into models/ (default: vggt_omega).
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
base=${AERO3R_BACKBONE_ROOT:-"$root/models"}
model=${1:-vggt_omega}

case "$model" in
  vggt_omega) repo=facebookresearch/vggt-omega; revision=48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6 ;;
  vggt)       repo=facebookresearch/vggt; revision=a288dd0f14786c93483e45524328726ab7b1b4ce ;;
  pi3|pi3x)   repo=yyfz/Pi3; revision=a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99 ;;
  mapanything) repo=facebookresearch/map-anything; revision=b9e220cd778b8559e8a868a553bc6890e684ae94 ;;
  da3)        repo=ByteDance-Seed/Depth-Anything-3; revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 ;;
  -h|--help)
    echo "Usage: bash scripts/setup_backbone.sh [vggt_omega|vggt|pi3|pi3x|mapanything|da3]"
    exit 0
    ;;
  *)
    echo "Usage: bash scripts/setup_backbone.sh [vggt_omega|vggt|pi3|pi3x|mapanything|da3]" >&2
    exit 2
    ;;
esac

mkdir -p "$base"
target="$base/${repo##*/}"
if [[ -e "$target" || -L "$target" ]]; then
  echo "Keeping existing source at $target (reference revision $revision)."
  exit 0
fi

work=$(mktemp -d "$base/.fetch-XXXXXXXX")
git init -q "$work"
git -C "$work" remote add origin "https://github.com/$repo.git"
git -C "$work" fetch --depth=1 origin "$revision"
git -C "$work" checkout --detach "$revision"
mv -Tn "$work" "$target"
echo "Installed $model source -> $target"
