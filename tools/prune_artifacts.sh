#!/usr/bin/env bash
# Keep only the artifacts that the documented pipeline produces/consumes.
# Everything else is already copied to archive/artifacts_20261129/.
set -u
cd "$(dirname "$0")/.." || exit 1

KEEP=(
  "stage1_cv_good_7+moderate_10+poor_1_wd3.pt"
  "stage1_cv_good_7+moderate_10+poor_1_wd3_metrics.json"
  "stage1_cv_newdata.pt"
  "stage1_cv_newdata_metrics.json"
)

keep() {
  local b="$1"
  for k in "${KEEP[@]}"; do
    [ "$b" = "$k" ] && return 0
  done
  return 1
}

removed=0
for f in ml/artifacts/*.pt ml/artifacts/*_metrics.json; do
  [ -e "$f" ] || continue
  b=$(basename "$f")
  if ! keep "$b"; then
    rm -f "$f"
    removed=$((removed + 1))
  fi
done

echo "removed: $removed"
echo "--- remaining .pt and metrics ---"
ls -1 ml/artifacts/*.pt ml/artifacts/*_metrics.json 2>/dev/null | sed 's|.*/||'
