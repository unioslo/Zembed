#!/bin/bash
#SBATCH --job-name=zembed_env
#SBATCH --account=ec258
#SBATCH --time=00:30:00
#SBATCH --qos=devel
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out

set -eE -o pipefail
if [ -f /etc/profile ]; then
  set +u || true
  . /etc/profile
  set -u
fi

echo "[zembed] Host: $(hostname)"
echo "[zembed] Start: $(date)"
echo "[zembed] Library: ${ZOTERO_LIBRARY_TYPE:-unset}/${ZOTERO_LIBRARY_ID:-unset}"
echo "[zembed] Storage dir: ${STORAGE_DIR:-unset}"
echo "[zembed] GGUF Model URL: ${GGUF_MODEL_URL:-unset}"

# Validate / prepare storage directory
if [ -z "${STORAGE_DIR:-}" ]; then
  echo "[zembed][warn] STORAGE_DIR not set; using current directory"
  STORAGE_DIR=$PWD
fi
mkdir -p "$STORAGE_DIR" "$STORAGE_DIR/logs" "$STORAGE_DIR/pdfs" "$STORAGE_DIR/chroma_db" "$STORAGE_DIR/models"
echo "[zembed] Directory skeleton: logs/, pdfs/, chroma_db/, models/"

module purge || true
module load Python/3.12.3-GCCcore-13.3.0 || module load Python/3.11 || true
module load SQLite/3.45.3-GCCcore-13.3.0 || echo "[zembed][warn] Unable to load SQLite/3.45.3; chromadb may fail"
VENV_PATH="$STORAGE_DIR/zotero_env"
if [ ! -d "$VENV_PATH" ]; then
  echo "[zembed] Creating venv at $VENV_PATH"
  python3 -m venv "$VENV_PATH"
fi
source "$VENV_PATH/bin/activate"
python -m pip install --upgrade pip wheel setuptools >/dev/null 2>&1 || true

REQS=(requests pyzotero sentence-transformers llama-cpp-python chromadb pypdf tqdm)
echo "[zembed] Installing Python packages: ${REQS[*]}"
python -m pip install --no-cache-dir "${REQS[@]}" >/dev/null
echo "[zembed] Package versions:"
python - <<'PYVERS'
import importlib, sqlite3
print(f"  sqlite runtime version: {sqlite3.sqlite_version}")
pkgs = ["requests","pyzotero","sentence_transformers","llama_cpp","chromadb","pypdf","tqdm"]
for p in pkgs:
  try:
    m = importlib.import_module(p)
    v = getattr(m, '__version__', 'unknown')
    print(f"  {p}: {v}")
  except Exception as e:
    print(f"  {p}: (import error) {e}")
PYVERS

echo "[zembed] llama-cpp-python installed"

# Run Zotero PDF embedding pipeline
echo "[zembed] Running Zotero PDF embedding pipeline..."
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
echo "[zembed] Submission directory: $SUBMIT_DIR"
cd "$SUBMIT_DIR" || { echo "[zembed][error] Cannot cd to $SUBMIT_DIR" >&2; exit 5; }
if [ ! -f zotero_embedding_pipeline.py ]; then
  echo "[zembed][error] zotero_embedding_pipeline.py not found in $SUBMIT_DIR" >&2
  ls -1 | head -50
  exit 6
fi
if python zotero_embedding_pipeline.py; then
  echo "[zembed] Pipeline completed successfully"
else
  echo "[zembed][error] Pipeline failed" >&2
  exit 4
fi

echo "[zembed] Done at $(date)"
