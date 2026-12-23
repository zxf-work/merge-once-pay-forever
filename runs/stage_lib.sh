#!/bin/bash
# stage_lib.sh -- helpers sourced by big_cluster.sbatch and big_submit.sh (never run directly).
# Stages >=100M inputs from public hosts into node-local $WORK/data/<name>/.
# DRY=1 turns every stage_* / gate_* function into a printer of the commands it would run.
: "${DRY:=0}"
FB=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks
HF_DEEP=https://huggingface.co/datasets/suchun/deep1b-mirror/resolve/main
HF_MARCO=https://huggingface.co/datasets/Cohere/msmarco-v2.1-embed-english-v3/resolve/main/passages_npy
STREAMS=${STREAMS:-4}              # parallel range chunks for prefix downloads
MARCO_STREAMS=${MARCO_STREAMS:-8}  # parallel MS MARCO shards
MARCO_WORKERS=${MARCO_WORKERS:-16} # msmarco conversion threads (convert_text_embeddings.py --workers)
GT_THREADS=${GT_THREADS:-64}       # msmarco in-job ground truth (text_gt.py --threads)
CHUNK_BYTES=$((2 << 30))           # 2 GiB range chunks (curl cannot combine -C - with -r, so we resume per chunk)
# LOCAL_DATA (e.g. ${SHARED_ROOT}/data): stage bigann100m/bigann10m by copying from this shared-FS copy instead of
#   downloading (2026-11-12: dl.fbaipublicfiles.com certificate expired; two jobs failed in staging).
#   Every copied file must match $LOCAL_DATA/bigann/staged.md5 ("<md5>  <ds>/<staged name>").
# LOCAL_ONLY=1: if the local copy is not usable, fail the job (exit 3) instead of falling back to the network.
LOCAL_DATA=${LOCAL_DATA:-}; LOCAL_ONLY=${LOCAL_ONLY:-0}
export HF_MARCO CHUNK_BYTES MARCO_WORKERS GT_THREADS
declare -a PHASES=()

log()   { echo "[$(date +%H:%M:%S)] $*"; }
die()   { log "FATAL: $*" >&2; exit "${2:-2}"; }
fsize() { stat -c %s "$1" 2>/dev/null || echo 0; }
run()   { if ((DRY)); then echo "+ $*"; else "$@"; fi; }
phase_begin() { _PH_N=$1; _PH_T=$(date +%s); }
phase_end()   { local t=$(( $(date +%s) - _PH_T )); PHASES+=("$_PH_N=$t"); log "phase $_PH_N: ${t}s"; }
# sub-phases inside a phase (msmarco download / convert / gt); no-ops under DRY
sub_begin() { ((DRY)) && return 0; _SP_N=$1; _SP_T=$(date +%s); }
sub_end()   { ((DRY)) && return 0; local t=$(( $(date +%s) - _SP_T )); PHASES+=("$_SP_N=$t"); log "sub-phase $_SP_N: ${t}s"; }

# ---------------------------------------------------------------- dataset table
ds_valid() { case $1 in bigann100m|bigann10m|deep100m|sift1b|msmarco100m|msmarco10m) return 0;; *) return 1;; esac; }
ds_n()     { case $1 in bigann100m|deep100m|msmarco100m) echo 100000000;; bigann10m|msmarco10m) echo 10000000;; sift1b) echo 1000000000;; esac; }
# msmarco100m: 207 GB fp16 shards + 205 GB base.f16bin coexist during conversion (+ out); fp32 control: 207 + 410 GB
ds_need_gb() { case $1 in msmarco100m) [[ ${KEEP_FP32:-0} == 1 ]] && echo 750 || echo 500;; sift1b) echo 250;;
                          msmarco10m) [[ ${KEEP_FP32:-0} == 1 ]] && echo 120 || echo 100;; *) echo 100;; esac; }
marco_gt_nq() { echo "${NQ:-1000}"; }   # in-job GT queries (= lifecycle --nq), k=100
marco_gt()    { echo "gt.q$(marco_gt_nq).k100.ibin"; }
ds_dim()   { case $1 in bigann*|sift1b) echo 128;; deep100m) echo 96;; msmarco*) echo 1024;; esac; }
# "file:bytes" lines for the final staged artefacts ("-" = size not fixed)
ds_files() {
  local n; n=$(ds_n "$1")
  case $1 in
    bigann100m) echo "base.u8bin:12800000008 query.public.10K.u8bin:1280008 GT_100M_bigann-100M:8000008";;
    bigann10m)  echo "base.u8bin:1280000008 query.public.10K.u8bin:1280008 GT_10M_bigann-10M:8000008";;
    deep100m)   echo "base.fbin:38400000008 query.public.10K.fbin:3840008 GT_100M_deep-100M:8000008";;
    sift1b)     echo "base.u8bin:128000000008 query.public.10K.u8bin:1280008 GT.public.1B.ibin:8000008";;
    msmarco*)   # fp16 route: base.f16bin; the fp32 control (KEEP_FP32=1) uses base.fbin instead
                if [[ ${KEEP_FP32:-0} == 1 ]]; then echo "base.fbin:$((8 + n*4096))"; else echo "base.f16bin:$((8 + n*2048))"; fi
                echo "query.fbin:$((8 + 10000*4096)) $(marco_gt):$((8 + $(marco_gt_nq)*100*8))";;
  esac | tr ' ' '\n' | grep .
}
verify_sizes() {  # dir ds -> 0 if every artefact exists with the exact size
  local d=$1 ds=$2 e f s ok=0
  while read -r e; do f=${e%%:*}; s=${e##*:}
    if [[ $s == - ]]; then [[ -s $d/$f ]] || { log "missing $d/$f"; ok=1; }
    elif [[ $(fsize "$d/$f") != "$s" ]]; then log "size mismatch $d/$f: $(fsize "$d/$f") != $s"; ok=1; fi
  done < <(ds_files "$ds"); return $ok
}
# header check: file expect_n(or -) expect_d(or -), int32 header (n,d)
check_header() {
  python3 -I - "$1" "$2" "$3" <<'PY'
import sys, numpy as np
f, n, d = sys.argv[1:4]
h = np.fromfile(f, dtype=np.int32, count=2)
bad = (d != '-' and h[1] != int(d)) or (n != '-' and h[0] != int(n))
print('header', f, h.tolist(), 'BAD' if bad else 'ok'); sys.exit(1 if bad else 0)
PY
}

# ---------------------------------------------------------------- downloads
remote_len() { curl -sIL --retry 3 "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}'; }
# whole-file resumable download: curl -L --retry 5 -C -  (want=0: unknown size)
dl_file() {
  local url=$1 dest=$2 want=${3:-0} a
  if ((DRY)); then echo "+ curl -sS -L --retry 5 --retry-delay 5 --retry-all-errors -C - -o $dest.part $url   # then size check == ${want} and mv"; return 0; fi
  if [[ $want != 0 && $(fsize "$dest") == "$want" ]]; then log "have $dest"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  for a in 1 2 3; do
    if [[ $want != 0 && $(fsize "$dest.part") == "$want" ]]; then break; fi
    curl -sS -L --retry 5 --retry-delay 5 --retry-all-errors -C - -o "$dest.part" "$url" && break
    log "dl_file attempt $a failed for $url"; sleep 10
  done
  if [[ $want != 0 && $(fsize "$dest.part") != "$want" ]]; then log "ERROR size $(fsize "$dest.part") != $want for $dest"; return 1; fi
  [[ -s $dest.part ]] || return 1
  mv "$dest.part" "$dest"
}
# one 2 GiB chunk of a prefix, resumed by re-requesting from the bytes already on disk (needs HTTP 206)
range_chunk() {
  local url=$1 dest=$2 i=$3 n=$4 dir start end want f a have
  dir=$dest.chunks; start=$((i*CHUNK_BYTES)); end=$(((i+1)*CHUNK_BYTES)); ((end>n)) && end=$n
  want=$((end-start)); f=$dir/$(printf %05d "$i")
  [[ $(fsize "$f") == "$want" ]] && return 0
  for a in 1 2 3 4 5 6; do
    have=$(fsize "$f.part"); ((have==want)) && break
    curl -sS -L --fail --retry 5 --retry-delay 5 -r $((start+have))-$((end-1)) -D "$f.hdr" "$url" >> "$f.part" || { sleep 5; continue; }
    grep -i '^HTTP/' "$f.hdr" | tail -1 | grep -q ' 206' || { echo "range not honoured for $url" >&2; rm -f "$f.part"; sleep 5; }
  done
  [[ $(fsize "$f.part") == "$want" ]] || { echo "chunk $i incomplete" >&2; return 1; }
  mv "$f.part" "$f"
}
# prefix of the first n bytes via HTTP range, STREAMS parallel chunks, then concatenated
fetch_range() {
  local url=$1 dest=$2 n=$3 nch i
  nch=$(( (n + CHUNK_BYTES - 1) / CHUNK_BYTES ))
  if ((DRY)); then
    echo "+ # $n bytes = $nch chunks of 2 GiB, $STREAMS in parallel; each chunk (resumable by offset):"
    echo "+ curl -sS -L --fail --retry 5 -r START-END -D HDR $url >> $dest.chunks/NNNNN.part   # must be HTTP 206"
    echo "+ cat chunks > $dest.part; test size == $n; mv $dest.part $dest"; return 0
  fi
  [[ $(fsize "$dest") == "$n" ]] && { log "have $dest"; return 0; }
  mkdir -p "$dest.chunks"
  export -f range_chunk fsize
  seq 0 $((nch-1)) | xargs -P "$STREAMS" -I{} bash -c 'range_chunk "$@"' _ "$url" "$dest" {} "$n" || return 1
  : > "$dest.part"
  for ((i=0;i<nch;i++)); do f=$dest.chunks/$(printf %05d $i); cat "$f" >> "$dest.part" && rm -f "$f" "$f.hdr"; done
  [[ $(fsize "$dest.part") == "$n" ]] || { log "ERROR assembled size $(fsize "$dest.part") != $n"; return 1; }
  mv "$dest.part" "$dest"; rm -rf "$dest.chunks"
}
marco_one() {  # dir NN : resumable download, size checked against the HTTP Content-Length (never 0 = unchecked)
  local dir=$1 nn=$2 want a
  for a in 1 2 3; do want=$(remote_len "$HF_MARCO/msmarco_v2.1_doc_segmented_$nn.npy"); [[ $want -gt 0 ]] && break; sleep 10; done
  [[ $want -gt 0 ]] || { log "ERROR no Content-Length for shard $nn"; return 1; }
  dl_file "$HF_MARCO/msmarco_v2.1_doc_segmented_$nn.npy" "$dir/msmarco_v2.1_doc_segmented_$nn.npy" "$want" && log "shard $nn ok ($want B)"; }
marco_shards() {  # dir lo hi
  local dir=$1 lo=$2 hi=$3
  if ((DRY)); then echo "+ seq -w $lo $hi | xargs -P $MARCO_STREAMS marco_one   # per shard NN: want=\$(curl -sIL URL | Content-Length); curl -sS -L --retry 5 --retry-delay 5 --retry-all-errors -C - -o $dir/msmarco_v2.1_doc_segmented_NN.npy.part $HF_MARCO/msmarco_v2.1_doc_segmented_NN.npy; size == want; mv"; return 0; fi
  mkdir -p "$dir"; export -f marco_one dl_file remote_len fsize log
  seq -w "$lo" "$hi" | xargs -P "$MARCO_STREAMS" -I{} bash -c 'marco_one "$@"' _ "$dir" {} || return 1
}
marco_check() {  # dir min_rows : every shard is a 2-D fp16 npy of d=1024, byte size matches header
  python3 -I - "$1" "$2" <<'PY'
import sys, glob, numpy as np, os
d, need = sys.argv[1], int(sys.argv[2]); tot = 0
for f in sorted(glob.glob(d + '/*.npy')):
    a = np.load(f, mmap_mode='r')
    assert a.dtype == np.float16 and a.ndim == 2 and a.shape[1] == 1024, (f, a.dtype, a.shape)
    assert os.path.getsize(f) == a.offset + a.size * 2, ('truncated', f)
    tot += a.shape[0]
print('shards ok, rows', tot); sys.exit(0 if tot >= need else 1)
PY
}

# ---------------------------------------------------------------- optional login-node cache
cache_on()  { [[ -n ${CACHE:-} ]]; }
_ch() { echo "${CACHE%%:*}"; }; _cd() { echo "${CACHE#*:}"; }
_ssh() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$@"; }
cache_pull() {  # ds dir : scp every artefact from the cache; 0 only if all present
  local ds=$1 d=$2 e f
  cache_on || return 1
  [[ $ds == msmarco* && ${KEEP_FP32:-0} == 1 ]] && return 1   # fp32 file is never cached
  while read -r e; do f=${e%%:*}
    _ssh "$(_ch)" "test -f '$(_cd)/$ds/$f'" 2>/dev/null || { log "cache miss: $ds/$f"; return 1; }; done < <(ds_files "$ds")
  while read -r e; do f=${e%%:*}
    scp -q -o BatchMode=yes "$(_ch):$(_cd)/$ds/$f" "$d/$f.part" && mv "$d/$f.part" "$d/$f" || return 1
  done < <(ds_files "$ds")
}
cache_push() {  # ds dir
  local ds=$1 d=$2 e f
  _ssh "$(_ch)" "mkdir -p '$(_cd)/$ds'" || return 1
  while read -r e; do f=${e%%:*}; [[ $f == base.fbin && $ds == msmarco* ]] && continue
    scp -q -o BatchMode=yes "$d/$f" "$(_ch):$(_cd)/$ds/$f.part" && _ssh "$(_ch)" "mv '$(_cd)/$ds/$f.part' '$(_cd)/$ds/$f'"
  done < <(ds_files "$ds")
}

# ---------------------------------------------------------------- local shared-FS copy (no network)
local_map() {  # ds -> "staged_name src_relative_to_LOCAL_DATA bytes" (base is a byte prefix of the 100M file)
  case $1 in
    bigann100m) printf '%s\n' "base.u8bin bigann/bigann_base.100M.u8bin 12800000008" \
                  "query.public.10K.u8bin bigann/query.public.10K.u8bin 1280008" \
                  "GT_100M_bigann-100M bigann/GT_100M_bigann-100M 8000008";;
    bigann10m)  printf '%s\n' "base.u8bin bigann/bigann_base.100M.u8bin 1280000008" \
                  "query.public.10K.u8bin bigann/query.public.10K.u8bin 1280008" \
                  "GT_10M_bigann-10M bigann/GT_10M_bigann-10M 8000008";;
    *) return 1;;
  esac
}
local_pull() {  # ds dir : copy from $LOCAL_DATA, then md5 against $LOCAL_DATA/bigann/staged.md5; 0 only if all match
  local ds=$1 d=$2 f rel n src man want got
  [[ -n $LOCAL_DATA ]] || return 1
  local_map "$ds" >/dev/null || { log "no local copy defined for $ds"; return 1; }
  man=$LOCAL_DATA/bigann/staged.md5
  [[ -s $man ]] || { log "local copy: manifest $man missing"; return 1; }
  while read -r f rel n; do
    src=$LOCAL_DATA/$rel
    (( $(fsize "$src") >= n )) || { log "local copy: $src missing or shorter than $n bytes"; return 1; }
    want=$(awk -v k="$ds/$f" '$2==k{print $1}' "$man")
    [[ -n $want ]] || { log "local copy: no md5 for $ds/$f in $man"; return 1; }
    head -c "$n" "$src" > "$d/$f.part" || return 1
    got=$(md5sum < "$d/$f.part" | cut -d' ' -f1)
    [[ $got == "$want" ]] || { log "local copy: md5 mismatch $ds/$f ($got != $want)"; rm -f "$d/$f.part"; return 1; }
    mv "$d/$f.part" "$d/$f"; log "local copy ok: $ds/$f <- $src ($n bytes, md5 $got)"
  done < <(local_map "$ds")
}

# ---------------------------------------------------------------- staging
fresh_stage() {  # ds dir
  local ds=$1 d=$2 n; n=$(ds_n "$ds")
  case $ds in
    bigann100m|bigann10m)
      local sz; sz=$(ds_files "$ds" | head -1 | cut -d: -f2)
      fetch_range "$FB/bigann/base.1B.u8bin" "$d/base.u8bin" "$sz" || return 1
      dl_file "$FB/bigann/query.public.10K.u8bin" "$d/query.public.10K.u8bin" 1280008 || return 1
      if [[ $ds == bigann100m ]]; then dl_file "$FB/GT_100M/bigann-100M" "$d/GT_100M_bigann-100M" 8000008 || return 1
      else dl_file "$FB/GT_10M/bigann-10M" "$d/GT_10M_bigann-10M" 8000008 || return 1; fi;;
    deep100m)
      fetch_range "$HF_DEEP/base.1B.fbin" "$d/base.fbin" 38400000008 || return 1
      dl_file "$HF_DEEP/query.public.10K.fbin" "$d/query.public.10K.fbin" 3840008 || return 1
      dl_file "$FB/GT_100M/deep-100M" "$d/GT_100M_deep-100M" 8000008 || return 1;;
    sift1b)
      dl_file "$FB/bigann/base.1B.u8bin" "$d/base.u8bin" 128000000008 || return 1
      dl_file "$FB/bigann/query.public.10K.u8bin" "$d/query.public.10K.u8bin" 1280008 || return 1
      dl_file "$FB/bigann/GT.public.1B.ibin" "$d/GT.public.1B.ibin" 8000008 || return 1;;
    msmarco100m|msmarco10m)
      # fp16 shards -> L2-normalised base.f16bin (fp32 base.fbin for the fp32 control) + 10K fp32 held-out
      # queries -> exact in-job GT (text_gt.py, first NQ queries, k=100) ; raw shards deleted after conversion
      local hi=52; [[ $ds == msmarco10m ]] && hi=05
      local raw=$WORK/raw/$ds; ((DRY)) && raw='$WORK/raw/'$ds
      local base=base.f16bin dt=float16; [[ ${KEEP_FP32:-0} == 1 ]] && { base=base.fbin; dt=float32; }
      sub_begin "download_$ds"; marco_shards "$raw" 00 "$hi" || return 1; sub_end
      run marco_check "$raw" $((n + 10000)) || { log "shard check failed"; return 1; }
      sub_begin "convert_$ds"
      run python bench/driver/convert_text_embeddings.py --src "$raw" --glob 'msmarco_v2.1_doc_segmented_*.npy' \
          --out-base "$d/$base" --out-query "$d/query.fbin" --n-base "$n" --n-query 10000 --normalize \
          --dtype "$dt" --workers "$MARCO_WORKERS" || return 1
      sub_end
      run rm -rf "$raw"
      sub_begin "gt_$ds"
      run python bench/driver/text_gt.py --base "$d/$base" --queries "$d/query.fbin" --nq "$(marco_gt_nq)" --k 100 \
          --block 2000000 --threads "$GT_THREADS" --out "$d/$(marco_gt)" || return 1
      sub_end
      run mkdir -p "$WORK/out/staging_$ds"
      run cp -f "$d/$base.meta.json" "$d/$(marco_gt).json" "$WORK/out/staging_$ds/";;
  esac
}
stage_dataset() {  # ds : stages into $WORK/data/<ds>/ (cache first, else public hosts)
  local ds=$1 d=$WORK/data/$1 fresh=0
  ((DRY)) && d='$WORK/data/'$1
  log "== stage $ds -> $d  (n=$(ds_n "$ds"))"
  run mkdir -p "$d"
  if ((DRY)); then
    [[ -n $LOCAL_DATA ]] && echo "+ local: copy from $LOCAL_DATA, md5 against bigann/staged.md5 (LOCAL_ONLY=$LOCAL_ONLY: $( ((LOCAL_ONLY)) && echo "no network fallback; the lines below are NOT run" || echo "network fallback below"))"
    cache_on && echo "+ cache: for each artefact scp ${CACHE}/$ds/<file> -> $d/ (if all exist); else:"
    fresh_stage "$ds" "$d"
    [[ ${CACHE_PUSH:-0} == 1 ]] && cache_on && echo "+ cache_push: scp artefacts -> $CACHE/$ds/"
    echo "+ verify sizes: $(ds_files "$ds" | tr '\n' ' ')"; return 0
  fi
  if [[ -n $LOCAL_DATA ]] && local_pull "$ds" "$d" && verify_sizes "$d" "$ds"; then log "staged $ds from local copy $LOCAL_DATA"
  elif ((LOCAL_ONLY)); then die "local staging of $ds from '${LOCAL_DATA}' failed and LOCAL_ONLY=1 (no network fallback)" 3
  elif cache_pull "$ds" "$d" && verify_sizes "$d" "$ds"; then log "cache hit for $ds"
  else
    cache_on && log "cache not usable for $ds; downloading"
    fresh_stage "$ds" "$d" || die "staging $ds failed" 3
    fresh=1
  fi
  verify_sizes "$d" "$ds" || die "size verification failed for $ds" 4
  if [[ $ds == bigann* ]]; then  # loader layout (datasets._bin_paths): data_root/bigann/bigann_base.100M.u8bin ...
    mkdir -p "$WORK/data/bigann"
    local gt; gt=$(ds_files "$ds" | sed -n 3p | cut -d: -f1)
    ln -sfn "$d/base.u8bin" "$WORK/data/bigann/bigann_base.100M.u8bin"
    ln -sfn "$d/query.public.10K.u8bin" "$WORK/data/bigann/query.public.10K.u8bin"
    ln -sfn "$d/$gt" "$WORK/data/bigann/$gt"
  fi
  if ((fresh)) && [[ ${CACHE_PUSH:-0} == 1 ]] && cache_on; then
    phase_begin "cache_push_$ds"; cache_push "$ds" "$d" || log "WARN cache push failed"; phase_end
  fi
}

# ---------------------------------------------------------------- gate
widen_u8() {  # src dst n(0 = header) d : u8bin -> float32 fbin, streaming
  python3 -I - "$@" <<'PY'
import sys, numpy as np
src, dst, n, d = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if n == 0: n = int(np.fromfile(src, dtype=np.int32, count=1)[0])
X = np.memmap(src, dtype=np.uint8, mode='r', offset=8, shape=(n, d))
with open(dst, 'wb') as f:
    np.array([n, d], dtype=np.int32).tofile(f)
    for s in range(0, n, 1 << 20): X[s:s + (1 << 20)].astype(np.float32).tofile(f)
PY
}
gate_dataset() {  # ds : prefix GT gate for deep100m/bigann100m, headers/sizes only for the rest
  local ds=$1 d=$WORK/data/$1 dim; dim=$(ds_dim "$ds")
  ((DRY)) && d='$WORK/data/'$1
  case $ds in
    deep100m)
      if ((DRY)); then echo "+ python bench/driver/verify_prefix_gt.py --base $d/base.fbin --n 100000000 --d 96 --queries $d/query.public.10K.fbin --gt $d/GT_100M_deep-100M --threads 32 --out \$WORK/out/gate_deep100m.json   # abort unless VERDICT PASS"; return 0; fi
      python bench/driver/verify_prefix_gt.py --base "$d/base.fbin" --n 100000000 --d 96 --queries "$d/query.public.10K.fbin" \
          --gt "$d/GT_100M_deep-100M" --threads 32 --out "$WORK/out/gate_deep100m.json" 2>&1 | tee "$WORK/out/gate_deep100m.log"
      grep -q '^VERDICT PASS' "$WORK/out/gate_deep100m.log" || die "GT gate verdict != PASS for deep100m" 5;;
    bigann100m)
      # verify_prefix_gt.py reads float32 fbin only: widen the u8 prefix + queries into a temp fbin (51 GB) first
      if ((DRY)); then echo "+ u8bin->fbin widen (python, streaming) base 100M x128, queries; verify_prefix_gt.py --d 128 --threads 32; rm temp"; return 0; fi
      mkdir -p "$WORK/gate"
      widen_u8 "$d/base.u8bin" "$WORK/gate/base.fbin" 100000000 128 \
        && widen_u8 "$d/query.public.10K.u8bin" "$WORK/gate/query.fbin" 0 128 || die "u8->fbin widening failed" 5
      python bench/driver/verify_prefix_gt.py --base "$WORK/gate/base.fbin" --n 100000000 --d 128 --queries "$WORK/gate/query.fbin" \
          --gt "$d/GT_100M_bigann-100M" --threads 32 --out "$WORK/out/gate_bigann100m.json" 2>&1 | tee "$WORK/out/gate_bigann100m.log"
      local ok=0; grep -q '^VERDICT PASS' "$WORK/out/gate_bigann100m.log" || ok=1
      rm -rf "$WORK/gate"; ((ok==0)) || die "GT gate verdict != PASS for bigann100m" 5;;
    *)
      if ((DRY)); then echo "+ header/size check only (check_header): $ds"; return 0; fi
      local e f
      while read -r e; do f=${e%%:*}
        case $f in
          base.fbin|base.u8bin|query.public.10K.*) check_header "$d/$f" - "$dim" || die "bad header $f" 5;;
          query.fbin) check_header "$d/$f" 10000 "$dim" || die "bad header $f" 5;;
          base.i8bin|base.f16bin) check_header "$d/$f" "$(ds_n "$ds")" "$dim" || die "bad header $f" 5;;
          gt.q*.k100.ibin) check_header "$d/$f" "$(marco_gt_nq)" 100 || die "bad header $f" 5;;
          GT*) check_header "$d/$f" 10000 100 || die "bad header $f" 5;;
        esac
      done < <(ds_files "$ds");;
  esac
}

# ---------------------------------------------------------------- default CMD, phases.json, copy-back
default_cmd() {  # dataset schedule R operators  (WORK stays a literal $WORK, expanded when CMD runs)
  local ds=$1 sch=$2 R=$3 ops=$4 n stem src
  n=$(ds_n "$ds"); stem=big_${ds}_${sch}_R${R}; [[ ${FP32_CONTROL:-0} == 1 ]] && stem=${stem}_fp32
  case $ds in
    bigann*) src="--src $ds";;
    deep100m) src="--src raw --base \$WORK/data/deep100m/base.fbin --queries \$WORK/data/deep100m/query.public.10K.fbin --gt \$WORK/data/deep100m/GT_100M_deep-100M";;
    sift1b) src="--src raw --base \$WORK/data/sift1b/base.u8bin --queries \$WORK/data/sift1b/query.public.10K.u8bin --gt \$WORK/data/sift1b/GT.public.1B.ibin";;
    msmarco*) local b=base.f16bin dt=float16; [[ ${FP32_CONTROL:-0} == 1 ]] && { b=base.fbin; dt=float32; }
              src="--src raw --base \$WORK/data/$ds/$b --queries \$WORK/data/$ds/query.fbin --gt \$WORK/data/$ds/$(marco_gt) --dtype $dt --hnsw_external";;
  esac
  echo "python -m bench.driver.lifecycle $src --n $n --nq ${NQ:-1000} --order random --schedule $sch --R $R --operators $ops" \
       "--seed_frac 0.05 --refine 0 --fresh_every proto --eval_entries both --repeats ${REPEATS:-1} --data_root \$WORK/data" \
       "--out \$WORK/out/$stem --trace \$WORK/out/traces/$stem --snapshot none --threads 64 --machine cluster"
}
# msmarco: the expected peak RSS of CMD (lifecycle --estimate, no data loaded); prints the command under DRY
print_estimate() {  # ds cmd
  local ds=$1 cmd=$2
  # only a single plain lifecycle command is re-run with --estimate (never a compound CMD)
  [[ $ds == msmarco* && $cmd == "python -m bench.driver.lifecycle "* && $cmd != *[\;\&\|\`]* && $cmd != *'$('* ]] || return 0
  local ecmd="$cmd --estimate --d $(ds_dim "$ds")"
  echo "+ $ecmd"
  if ! (eval "$ecmd") 2>/dev/null; then
    echo "  (estimate not available here: needs the built mergebench; it is printed again in the job log)"
  fi
}
write_phases() {  # file
  python3 -I - "$1" "${SLURM_JOB_ID:-local}" "$(hostname)" "${DATASET:-}" "${CMD:-}" \
    "$(du -sb "$WORK/data" 2>/dev/null | cut -f1)" "$(du -sb "$WORK/out" 2>/dev/null | cut -f1)" \
    "$(du -sb "$RES" 2>/dev/null | cut -f1)" "$(df -B1 --output=avail /tmp | tail -1 | tr -d ' ')" "${PHASES[@]}" <<'PY'
import sys, json, time
f, job, host, ds, cmd, dd, od, rd, free = sys.argv[1:10]
json.dump({'job': job, 'host': host, 'dataset': ds, 'cmd': cmd, 'written': time.strftime('%F %T'),
           'bytes': {'work_data': int(dd or 0), 'work_out': int(od or 0), 'results_dir': int(rd or 0), 'tmp_free_now': int(free or 0)},
           'phases_s': {k: int(v) for k, v in (p.split('=') for p in sys.argv[10:])}}, open(f, 'w'), indent=1)
PY
}
_COPIED=0
copy_back() {
  ((_COPIED)) && return 0; _COPIED=1
  [[ -d $WORK/out ]] || return 0
  local J=$WORK/out/job_${SLURM_JOB_ID:-local} ob t0
  mkdir -p "$J"; cp -f "${SHARED_ROOT}/logs/big_${SLURM_JOB_ID:-x}.out" "$J/slurm.out" 2>/dev/null || true
  write_phases "$J/phases.json"
  ob=$(du -sb "$WORK/out" | cut -f1); log "out size: $ob B"
  phase_begin copy_project
  mkdir -p "$RES"
  if (( ob < 5000000000 )); then rsync -a "$WORK/out/" "$RES/" || log "WARN copy to /shared failed"
  else log "out >= 5 GB: copying JSON + logs only to /shared"
    rsync -a --prune-empty-dirs --exclude='traces/' --include='*/' --include='*.json' --include='*.npz' --include='*.log' --include='*.out' --exclude='*' "$WORK/out/" "$RES/" || log "WARN copy to /shared failed"
  fi
  phase_end
  phase_begin copy_cpu; t0=$(date +%s)
  local XR=${CPU_RES:-mvi/results/A/cluster}   # cpu archive, relative to ~ (override e.g. CPU_RES=mvi_pc/results/A/cluster)
  ssh -o BatchMode=yes -o ConnectTimeout=30 cpu-server "mkdir -p ~/$XR" \
    && rsync -a -e 'ssh -o BatchMode=yes' "$WORK/out/" "cpu-server:~/$XR/" \
    && log "cpu rsync ok: $ob B in $(( $(date +%s) - t0 ))s" || log "WARN cpu rsync failed (results are still in /shared if small)"
  phase_end
  write_phases "$J/phases.json"; mkdir -p "$RES/job_${SLURM_JOB_ID:-local}"; cp -f "$J/phases.json" "$RES/job_${SLURM_JOB_ID:-local}/" 2>/dev/null
  rsync -a -e 'ssh -o BatchMode=yes' "$J/phases.json" "cpu-server:~/${CPU_RES:-mvi/results/A/cluster}/job_${SLURM_JOB_ID:-local}/" 2>/dev/null || true
}
