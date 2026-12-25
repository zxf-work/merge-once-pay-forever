#!/usr/bin/env bash
# Fetch the third-party code used by the benchmark (not redistributed here). usage: third_party/fetch_third_party.sh [DEST]
# DEST (default: third_party/src) receives the HNSW-Merger, FGIM and RNSM (hnsw-merge) clones; hnswlib headers go to bench/third_party/hnswlib
# (the include path bench/CMakeLists.txt expects). cuVS is a pip wheel, see README, Quick start step 2.
# PYTHON=... picks the interpreter whose pip downloads the hnswlib sdist (default python3).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(dirname "$HERE")"
DEST="${1:-$HERE/src}"; mkdir -p "$DEST"

# 1. hnswlib 0.8.0 headers from the PyPI sdist, checked header by header.
HL="$REPO/bench/third_party/hnswlib"
if [ ! -f "$HL/hnswalg.h" ]; then
  tmp=$(mktemp -d)
  "${PYTHON:-python3}" -m pip download --no-binary :all: --no-deps --no-build-isolation -d "$tmp" hnswlib==0.8.0
  tar -xzf "$tmp"/hnswlib-0.8.0.tar.gz -C "$tmp"
  mkdir -p "$HL"; cp "$tmp"/hnswlib-0.8.0/hnswlib/*.h "$HL"/; cp "$tmp"/hnswlib-0.8.0/LICENSE "$HL"/
  rm -rf "$tmp"
fi
(cd "$HL" && shasum -a 256 -c "$HERE/hnswlib-0.8.0.sha256")

# 2. HNSW-Merger (Apache-2.0) at the commit we ran, plus our patches.
clone() { # url dir commit
  if [ ! -d "$2/.git" ]; then git clone "$1" "$2"; fi
  git -C "$2" fetch -q origin && git -C "$2" checkout -q "$3"
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ] || { echo "commit mismatch in $2" >&2; exit 1; }
}
clone https://github.com/Kimchuls/HNSWMerger "$DEST/HNSWMerger" 88f6b7179f651cf5f284bd4e52249a4b1323b5af
git -C "$DEST/HNSWMerger" diff --quiet && git -C "$DEST/HNSWMerger" apply "$REPO"/bench/third_party_merge/patches/hnswmerger_0001_*.patch
# beam-study copy (Section 5 HM-port beam sweep): 0001 + 0002 in a separate tree; the faithful tree stays as above.
if [ ! -d "$DEST/HNSWMerger_beam" ]; then
  git clone -q "$DEST/HNSWMerger" "$DEST/HNSWMerger_beam" && git -C "$DEST/HNSWMerger_beam" checkout -q 88f6b7179f651cf5f284bd4e52249a4b1323b5af
  for p in "$REPO"/bench/third_party_merge/patches/hnswmerger_000[12]_*.patch; do git -C "$DEST/HNSWMerger_beam" apply "$p"; done
fi

# 3. FGIM, repository pg-fast-merging (MIT), plus our patch.
clone https://github.com/Mingle-2012/pg-fast-merging "$DEST/pg-fast-merging" ac608609c77055c7cf258674a7cefac23ba464ff
git -C "$DEST/pg-fast-merging" diff --quiet && git -C "$DEST/pg-fast-merging" apply "$REPO"/bench/third_party_merge/patches/fgim_0001_*.patch
# 4. RNSM code, repository hnsw-merge (Apache-2.0), plus our patch to their RGTM example driver (not used by our wrapper).
clone https://github.com/JingLiuchang/hnsw-merge "$DEST/hnsw-merge" 854e68eb8065b2fc70dbade3384030fcf5808476
git -C "$DEST/hnsw-merge" diff --quiet && git -C "$DEST/hnsw-merge" apply "$REPO"/bench/third_party_merge/patches/rnsm_0001_*.patch
echo "third-party code ready under $DEST and $HL"
