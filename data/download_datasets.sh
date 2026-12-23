#!/usr/bin/env bash
# Idempotent dataset staging. usage: download_datasets.sh [DATA_ROOT] [which...]
# which in: sift gist glove deep10m openai (default: all).
# Each file lands under <root>/<name>/, size-checked, logged to <root>/logs/.
# URLs and sizes as of 2026-11-05 (verified by HEAD requests).
set -uo pipefail
ROOT="${1:-data}"; shift || true
WHICH="${*:-sift gist glove deep10m openai}"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/download_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }
fail=0

size_of() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }

# fetch_http URL DEST EXPECTED_BYTES  (resumable; skips when size already matches)
fetch_http() {
  local url="$1" dest="$2" want="$3"
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ] && [ "$(size_of "$dest")" = "$want" ]; then log "skip $dest (size ok)"; return 0; fi
  log "download $url -> $dest"
  wget -c -nv --tries=5 --timeout=60 -O "$dest" "$url" >>"$LOG" 2>&1
  local got; got=$(size_of "$dest")
  if [ "$got" != "$want" ]; then log "SIZE MISMATCH $dest got=$got want=$want"; fail=1; return 1; fi
  log "ok $dest"
}

do_sift() {  # SIFT1M and siftsmall (TEXMEX); checksums in data/SHA256SUMS
  local d="$ROOT/sift1m"; mkdir -p "$d" "$ROOT/siftsmall"
  [ -f "$d/sift/sift_base.fvecs" ] && { log "skip sift1m (base present)"; return 0; }
  wget --passive-ftp -c -nv --tries=5 -O "$ROOT/sift.tgz" ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz >>"$LOG" 2>&1
  wget --passive-ftp -c -nv --tries=5 -O "$ROOT/siftsmall.tgz" ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz >>"$LOG" 2>&1
  tar -xzf "$ROOT/sift.tgz" -C "$d" && tar -xzf "$ROOT/siftsmall.tgz" -C "$ROOT/siftsmall" && log "ok sift1m, siftsmall" || fail=1
}

do_gist() {
  local d="$ROOT/gist1m"; mkdir -p "$d"
  if [ -f "$d/gist/gist_base.fvecs" ] && [ "$(size_of "$d/gist/gist_base.fvecs")" = 3844000000 ]; then
    log "skip gist1m (base present)"; return 0; fi
  log "download gist.tar.gz (ftp)"
  wget --passive-ftp -c -nv --tries=5 -O "$d/gist.tar.gz" ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz >>"$LOG" 2>&1
  if [ "$(size_of "$d/gist.tar.gz")" != 2740172684 ]; then log "SIZE MISMATCH gist.tar.gz"; fail=1; return 1; fi
  tar -xzf "$d/gist.tar.gz" -C "$d" >>"$LOG" 2>&1 && rm -f "$d/gist.tar.gz"
  [ "$(size_of "$d/gist/gist_base.fvecs")" = 3844000000 ] && log "ok gist1m" || { log "gist base size bad"; fail=1; }
}

do_glove() {
  fetch_http http://ann-benchmarks.com/glove-100-angular.hdf5 "$ROOT/glove100/glove-100-angular.hdf5" 485413888
}

do_deep10m() {
  # Primary: ann-benchmarks HDF5 (reachable from the cluster; 9.99M train x 96 f32, 10K test, angular).
  local d="$ROOT/deep1b"
  if fetch_http http://ann-benchmarks.com/deep-image-96-angular.hdf5 "$d/deep-image-96-angular.hdf5" 3848008288; then
    return 0
  fi
  # Fallback: Yandex bucket (unreachable from the cluster; dl.fbaipublicfiles deep1b path returned 403).
  log "falling back to Yandex fbin mirror"; fail=0
  local Y=https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP
  fetch_http "$Y/base.10M.fbin" "$d/base.10M.fbin" 3840000008
  fetch_http "$Y/query.public.10K.fbin" "$d/query.public.10K.fbin" 3840008
  fetch_http "$Y/groundtruth.public.10K.ibin" "$d/groundtruth.public.10K.ibin" 4000008
  # For a DEEP-100M prefix: curl -r 0-$((8+100000000*96*4-1)) -o deep1b/base.100M.fbin $Y/base.1B.fbin
}

do_openai() {
  local d="$ROOT/openai1m"; mkdir -p "$d"
  if ls "$d"/data/*.parquet >/dev/null 2>&1 && [ "$(ls "$d"/data/*.parquet | wc -l)" -ge 26 ]; then log "skip openai1m (26 shards)"; return 0; fi
  log "snapshot_download KShivendu/dbpedia-entities-openai-1M"
  python -m pip install -q huggingface_hub >>"$LOG" 2>&1
  python - "$d" >>"$LOG" 2>&1 <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download('KShivendu/dbpedia-entities-openai-1M', repo_type='dataset',
                  local_dir=sys.argv[1], allow_patterns=['*.parquet'])
PY
  local c; c=$(ls "$d"/data/*.parquet 2>/dev/null | wc -l)
  [ "$c" -ge 26 ] && log "ok openai1m ($c shards)" || { log "openai1m: only $c shards"; fail=1; }
}

for w in $WHICH; do
  case "$w" in
    sift) do_sift ;; gist) do_gist ;; glove) do_glove ;; deep10m|deep) do_deep10m ;; openai) do_openai ;;
    *) log "unknown target $w"; fail=1 ;;
  esac
done
log "done fail=$fail"; exit $fail
