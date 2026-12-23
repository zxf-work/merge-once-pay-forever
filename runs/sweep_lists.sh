# Build-parameter sweep job lists (sourced by the launchers). Cheap cells first.
SIFT_CELLS="8:64 8:100 16:64 16:100 8:200 16:200 32:100 48:100 8:400 32:200 16:400 48:200 32:400 48:400"
GIST_CELLS="16:64 16:100 8:200 16:200 32:100 48:200 16:400 32:200 32:400"
BEAMS="8 16 24 32 48 64 96"
del_gpu() { for c in $SIFT_CELLS; do echo cell:sift1m:$c; done
  for M in 8 16 32 48; do for b in $BEAMS; do echo beam:sift1m:$M:200:$b; done; done
  for M in 16 32; do for b in $BEAMS; do echo beam:gist1m:$M:200:$b; done; done; }
ext_cpu() { for c in $SIFT_CELLS; do echo sift1m:$c; done; for c in $GIST_CELLS; do echo gist1m:$c; done; }
del_gist() { for c in $GIST_CELLS; do echo cell:gist1m:$c; done; }
