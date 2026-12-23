// OpenMP shims: the harness compiles with or without OpenMP. When the compiler has
// no OpenMP runtime (Apple clang without libomp), these make every omp_* call a no-op
// and all code runs single-threaded. `#pragma omp` lines are then ignored by the compiler.
#pragma once
#ifdef _OPENMP
#include <omp.h>
#define MB_HAS_OPENMP 1
#else
#define MB_HAS_OPENMP 0
inline int omp_get_thread_num() { return 0; }
inline int omp_get_num_threads() { return 1; }
inline int omp_get_max_threads() { return 1; }
inline void omp_set_num_threads(int) {}
inline double omp_get_wtime() { return 0.0; }
#endif
