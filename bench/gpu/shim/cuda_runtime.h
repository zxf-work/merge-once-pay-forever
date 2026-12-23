/* Minimal CUDA runtime declarations for cagra_chain: the GPU server has no CUDA toolkit headers and
 * the cuvs-cu12 wheel's cuda_runtime.h needs crt/ headers it does not ship. Declares only cudaStream_t (used by the
 * cuVS C API headers) and the five stable runtime calls cagra_chain makes; linked against the wheel's libcudart.so.12. */
#ifndef MB_CUDA_RUNTIME_SHIM_H
#define MB_CUDA_RUNTIME_SHIM_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct CUstream_st* cudaStream_t;
typedef int cudaError_t;
/* library_types.h values (used by the IVF-PQ params struct in cuvs/neighbors/ivf_pq.h) */
typedef enum cudaDataType_t { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_R_16F = 2, CUDA_R_8I = 3, CUDA_R_8U = 8,
                              CUDA_R_16BF = 14 } cudaDataType_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2,
                      cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
cudaError_t cudaMalloc(void** p, size_t size);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind);
cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b);
const char* cudaGetErrorString(cudaError_t e);
#ifdef __cplusplus
}
#endif
#endif
