#!/usr/bin/env python3
"""Stream text-embedding shards (.npy float16/32 matrices, or parquet with an 'emb' list column)
into a base file plus a held-out float32 query .fbin.

Output dtypes (--dtype):
  float32 (default, unchanged behaviour): base .fbin  = int32 n, int32 d, n*d float32 rows.
  float16: base .f16bin = int32 n, int32 d, n*d float16 rows (rows normalised in fp32, then cast with
           numpy round-to-nearest-even). Read by `lifecycle --src raw --base X.f16bin` (--dtype float16)
           and by bench/driver/text_gt.py. The query file is always float32 (normalised in fp32, not rounded).

Memory: shards are memory-mapped and processed in chunks of --chunk rows (default 131072 = 0.5 GB fp32
at d=1024); at most --workers chunks are in flight (default 1), so RAM never holds more than one shard
(workers x chunk rows must stay below a shard, ~1.7M rows for MS MARCO). Workers are threads (numpy
releases the GIL in the cast / norm kernels); output order is the input order.

Primary use (MS MARCO v2.1 Embed-v3 English, 1024-d, Cohere; embeddings Apache-2.0, text under the
MS MARCO v2.1 / TREC-RAG 2024 licence):
  python bench/driver/convert_text_embeddings.py --src .../passages_npy --glob 'msmarco_v2.1_doc_segmented_*.npy' \
      --out-base base.f16bin --out-query query.fbin --n-base 100000000 --n-query 10000 --normalize --dtype float16
  --n-base 10000000 gives the 10M tier from the same files (first shards only).
Held-out queries: n-query row indices drawn with a seeded RNG (--seed) from the first n-base+n-query rows;
they are removed from the base, so base has exactly n-base rows and shares no row with the queries.
Writes <out-base>.meta.json (shards used, rows per shard and rows taken, seed, normalisation, dtype,
licence) and <out-base>.qidx.npy (global source row of every query).
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

LICENCE = ("Cohere/msmarco-v2.1-embed-english-v3 HF card: embeddings 'provided as Apache 2.0'; text data and "
           "qrels follow the MSMARCO v2.1 licence. Source corpus: TREC-RAG 2024 (MS MARCO v2.1 segmented docs).")


def shard_rows(f):
    if f.endswith(".npy"):
        return int(np.load(f, mmap_mode="r").shape[0])
    import pyarrow.parquet as pq
    return int(pq.ParquetFile(f).metadata.num_rows)


def shard_iter(files, chunk, need):
    """Yields (file, chunk view) in row order, stopping after `need` rows (the shard is an mmap; a parquet
    shard is decoded batch by batch)."""
    pos = 0
    for f in files:
        if pos >= need:
            return
        if f.endswith(".npy"):
            a = np.load(f, mmap_mode="r")
            for s in range(0, a.shape[0], chunk):
                if pos >= need:
                    return
                blk = a[s:s + min(chunk, need - pos)]
                pos += len(blk)
                yield f, blk
        else:  # parquet, column 'emb'
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(f)
            for b in pf.iter_batches(batch_size=chunk, columns=["emb"]):
                if pos >= need:
                    return
                col = b.column(0)
                d = len(col[0])
                blk = np.asarray(col.values.to_numpy(zero_copy_only=False)).reshape(-1, d)[:need - pos]
                pos += len(blk)
                yield f, blk


def prep(blk, normalize, out_dtype, isq_slice):
    """fp32 conversion + optional L2 normalisation (fp32), split into (base rows in out_dtype, query rows fp32)."""
    x = np.asarray(blk, dtype=np.float32)            # copy (also materialises the mmap pages)
    if normalize:
        nrm = np.sqrt(np.einsum("ij,ij->i", x, x))
        x /= np.maximum(nrm, 1e-12)[:, None]
    q = np.ascontiguousarray(x[isq_slice]) if isq_slice.any() else None
    b = x[~isq_slice] if isq_slice.any() else x
    return np.ascontiguousarray(b, dtype=out_dtype), q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--glob", default="*.npy")
    ap.add_argument("--out-base", required=True); ap.add_argument("--out-query", required=True)
    ap.add_argument("--n-base", type=int, default=10_000_000); ap.add_argument("--n-query", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--chunk", type=int, default=131072)
    ap.add_argument("--normalize", action="store_true", help="L2-normalise rows in fp32 (cosine -> L2 ranking)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"],
                    help="base storage: float32 .fbin (default) or float16 .f16bin (queries stay float32)")
    ap.add_argument("--workers", type=int, default=1, help="chunks converted in parallel (threads)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, a.glob)))
    if not files: sys.exit("no shards found")
    out_dtype = np.float16 if a.dtype == "float16" else np.float32
    if a.dtype == "float16" and not a.out_base.endswith(".f16bin"):
        print(f"WARNING: --dtype float16 but {a.out_base} does not end in .f16bin (lifecycle picks the dtype by extension)")
    need = a.n_base + a.n_query
    # rows per shard from the headers only (cheap); keep just the shards the prefix needs
    rows, used, tot = [], [], 0
    for f in files:
        if tot >= need: break
        r = shard_rows(f); rows.append(r); used.append(f); tot += r
    if tot < need: sys.exit(f"only {tot} rows available in {len(files)} shards, need {need}")
    rng = np.random.default_rng(a.seed)
    qidx = np.sort(rng.choice(need, a.n_query, replace=False))
    isq = np.zeros(need, dtype=bool); isq[qidx] = True
    fb = open(a.out_base, "wb"); fq = open(a.out_query, "wb")
    hdr = np.zeros(2, dtype=np.int32); fb.write(hdr.tobytes()); fq.write(hdr.tobytes())
    pos = nb = nq = 0; d = None; t0 = time.time(); last = t0
    taken = {os.path.basename(f): 0 for f in used}
    nw = max(1, a.workers)
    with ThreadPoolExecutor(nw) as ex:
        pend = []

        def drain(k):
            nonlocal nb, nq
            while len(pend) > k:
                b, q = pend.pop(0).result()
                if q is not None: fq.write(q.tobytes()); nq += len(q)
                if len(b): fb.write(b.tobytes()); nb += len(b)

        for f, blk in shard_iter(used, a.chunk, need):
            d = blk.shape[1]
            taken[os.path.basename(f)] += len(blk)
            pend.append(ex.submit(prep, blk, a.normalize, out_dtype, isq[pos:pos + len(blk)]))
            pos += len(blk)
            drain(nw)
            if time.time() - last > 30:
                last = time.time(); el = last - t0
                print(f"{pos:,}/{need:,} rows  {el:.0f}s  {pos * d * blk.itemsize / el / 1e6:.0f} MB/s in", flush=True)
        drain(0)
    if pos < need: sys.exit(f"only {pos} rows available, need {need}")
    for fh, n in ((fb, nb), (fq, nq)):
        fh.seek(0); fh.write(np.array([n, d], dtype=np.int32).tobytes()); fh.close()
    assert nb == a.n_base and nq == a.n_query, (nb, nq)
    np.save(a.out_base + ".qidx.npy", qidx)
    el = time.time() - t0
    meta = {"n_base": nb, "n_query": nq, "dim": d, "seed": a.seed,
            "query_rule": f"{a.n_query} rows drawn without replacement (numpy default_rng({a.seed}).choice) from the first "
                          f"{need} source rows, removed from the base; source row ids in {os.path.basename(a.out_base)}.qidx.npy",
            "normalized": a.normalize,
            "normalisation": "rows L2-normalised in float32 before the cast" if a.normalize else "none",
            "dtype": a.dtype, "base_format": (".f16bin: int32 n, int32 d, float16 rows" if a.dtype == "float16"
                                              else ".fbin: int32 n, int32 d, float32 rows"),
            "query_format": ".fbin float32 (int32 n, int32 d header)",
            "shards_used": [os.path.basename(f) for f in used],
            "rows_per_shard": {os.path.basename(f): r for f, r in zip(used, rows)},
            "rows_taken_per_shard": taken, "licence": LICENCE,
            "source": "https://huggingface.co/datasets/Cohere/msmarco-v2.1-embed-english-v3 (passages_npy)",
            "convert_seconds": round(el, 1), "workers": nw, "chunk": a.chunk}
    json.dump(meta, open(a.out_base + ".meta.json", "w"), indent=1)
    print(f"done base {nb} x {d} {a.dtype} -> {a.out_base}; queries {nq} float32 -> {a.out_query}; {el:.0f}s", flush=True)


if __name__ == "__main__":
    main()
