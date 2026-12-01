#!/usr/bin/env bash
# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
#
# Full gg pipeline, in order. See docs/gg_pipeline.md.
#   GG_DATA_DIR : folder with x_train_final.csv, x_test_final.csv, x_Italia.csv, y_test_zero.csv
#                 (default: <repo>/data). Intermediate parquet files are written there too.
#   GG_OUT_DIR  : folder for prediction CSVs (default: <repo>/outputs).
# Usage:
#   bash scripts/gg_run_all.sh [all|prep|senat|universal|raw]
set -euo pipefail
cd "$(dirname "$0")/.."
STEP="${1:-all}"
PY="${PYTHON:-python}"
echo "GG_DATA_DIR=${GG_DATA_DIR:-data}  GG_OUT_DIR=${GG_OUT_DIR:-outputs}  step=$STEP"

prep() {
  $PY scripts/gg_prep_features.py          # CSV -> parquet, no text            (~2 min)
  $PY scripts/gg_clean_text.py             # duplicate / placeholder flags      (~1 min)
  $PY scripts/gg_prep_text.py --source senat   # Senate texts for the TF-IDF    (~30 s)
}
raw()       { $PY scripts/gg_submission_raw.py; }          # raw nrc means, all test ids (~10 s)
senat()     { $PY scripts/gg_senat_pseudolabel.py; }       # Senate text model + calibration (~30 min)
universal() { $PY scripts/gg_universal.py; }               # any-parliament model (~1-2 h)

case "$STEP" in
  prep) prep ;;
  raw) raw ;;
  senat) senat ;;
  universal) universal ;;
  all) prep; raw; senat; universal ;;
  *) echo "unknown step: $STEP" >&2; exit 1 ;;
esac
echo "done: $STEP"
