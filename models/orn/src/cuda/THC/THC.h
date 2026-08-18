#pragma once
#include <ATen/ATen.h>
#include <ATen/ATenCUDA.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
struct THCState {};
namespace at {
namespace cuda {
inline THCState* getCurrentTHC() { return nullptr; }
}  // namespace cuda
}  // namespace at
inline THCState* THCState_getDefault() { return nullptr; }
inline THCState* THCState_getCurrent() { return nullptr; }
inline cudaStream_t THCState_getCurrentStream(THCState* /*state*/ = nullptr) {
  return c10::cuda::getCurrentCUDAStream(-1).stream();
}
inline cudaStream_t THCState_getCurrentStream(THCState* /*state*/, int /*deviceIndex*/) {
  return c10::cuda::getCurrentCUDAStream(-1).stream();
}
inline void THCState_getCurrentStream(THCState* /*state*/, int /*deviceIndex*/, cudaStream_t* stream) {
  *stream = c10::cuda::getCurrentCUDAStream(-1).stream();
}
inline void THCState_setCurrentStream(THCState* /*state*/, cudaStream_t /*stream*/) {}
inline void THCState_setCurrentStream(THCState* /*state*/, int /*deviceIndex*/, cudaStream_t /*stream*/) {}
inline void THCState_setStream(THCState* /*state*/, int /*deviceIndex*/, cudaStream_t /*stream*/) {}
inline void THCudaCheck(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(error));
  }
}
inline void THCudaCheck(cudaError_t error, const char* file, int line) {
  (void)file;
  (void)line;
  THCudaCheck(error);
}
#ifndef THC_CHECK
#define THC_CHECK(call) \
  do { \
    cudaError_t thc_check_error = (call); \
    THCudaCheck(thc_check_error); \
  } while (0)
#endif
