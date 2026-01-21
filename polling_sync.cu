/**
 * @Description  : CUDA kernels for polling-based CPU-GPU synchronization
 * @Author       : Generated
 * @Date         : 2025-01-20
 * @Version      : 1.0.0
 *
 * These kernels implement the GPU side of the polling synchronization protocol:
 * 1. Copy data from device to pinned host buffer
 * 2. Set up task descriptor
 * 3. Signal CPU by writing to signal flag
 * 4. Poll signal flag waiting for CPU completion
 * 5. Copy result from pinned host buffer back to device
 */

#include "polling_sync.h"

#include <cuda_runtime.h>
#include <cstdio>

namespace polling_sync {

// Memory fence to ensure visibility across CPU-GPU boundary
__device__ __forceinline__ void gpu_memory_fence() {
  __threadfence_system();
}

/**
 * @brief Kernel: Copy input data to host buffer and signal CPU
 *
 * Single-thread kernel that:
 * 1. Copies input data from device to pinned host buffer (byte-by-byte for simplicity)
 * 2. Sets up task descriptor
 * 3. Issues memory fence
 * 4. Sets signal to GPU_DATA_READY
 */
__global__ void signal_cpu_kernel(
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    const char* device_input,
    size_t input_size) {

  // Only thread 0 does the work
  if (threadIdx.x != 0) return;

  char* host_input = static_cast<char*>(slot->host_input_buffer);

  // Copy input data to host buffer
  // Note: For better performance, could use cooperative groups or multiple threads
  for (size_t i = 0; i < input_size; i++) {
    host_input[i] = device_input[i];
  }

  // Set up task descriptor
  slot->task.func_ptr = func_ptr;
  slot->task.user_data = user_data;
  slot->task.input_size = input_size;
  slot->task.output_size = 0;  // Will be set by CPU if needed

  // Memory fence to ensure all writes are visible
  gpu_memory_fence();

  // Signal CPU that data is ready
  slot->signal = SIGNAL_GPU_DATA_READY;

  // Another fence to ensure signal write is visible
  gpu_memory_fence();
}

/**
 * @brief Kernel: Wait for CPU completion and copy result back
 *
 * Single-thread kernel that:
 * 1. Polls signal flag waiting for CPU_DONE
 * 2. Copies output data from pinned host buffer to device
 * 3. Resets signal to IDLE
 */
__global__ void wait_cpu_kernel(
    SyncSlot* slot,
    char* device_output,
    size_t output_size) {

  // Only thread 0 does the work
  if (threadIdx.x != 0) return;

  // Poll for CPU completion
  while (true) {
    // Memory fence before reading signal
    gpu_memory_fence();

    int32_t sig = slot->signal;

    if (sig == SIGNAL_CPU_DONE) {
      break;
    }

    // Optional: Could add a small delay here to reduce memory bus pressure
    // For now, busy wait for lowest latency
  }

  // Memory fence to ensure we see CPU's writes
  gpu_memory_fence();

  // Copy output data back to device
  const char* host_output = static_cast<const char*>(slot->host_output_buffer);
  for (size_t i = 0; i < output_size; i++) {
    device_output[i] = host_output[i];
  }

  // Reset signal to IDLE for next round
  gpu_memory_fence();
  slot->signal = SIGNAL_IDLE;
  gpu_memory_fence();
}

/**
 * @brief Combined kernel: Signal CPU, wait, and retrieve result
 *
 * This combines signal_cpu_kernel and wait_cpu_kernel for cases where
 * we want to do both in a single kernel launch.
 */
__global__ void submit_and_wait_kernel(
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    const char* device_input,
    size_t input_size,
    char* device_output,
    size_t output_size) {

  // Only thread 0 does the work
  if (threadIdx.x != 0) return;

  char* host_input = static_cast<char*>(slot->host_input_buffer);

  // === Phase 1: Copy input and signal CPU ===

  // Copy input data to host buffer
  for (size_t i = 0; i < input_size; i++) {
    host_input[i] = device_input[i];
  }

  // Set up task descriptor
  slot->task.func_ptr = func_ptr;
  slot->task.user_data = user_data;
  slot->task.input_size = input_size;
  slot->task.output_size = output_size;

  // Memory fence and signal CPU
  gpu_memory_fence();
  slot->signal = SIGNAL_GPU_DATA_READY;
  gpu_memory_fence();

  // === Phase 2: Wait for CPU and copy result back ===

  // Poll for CPU completion
  while (true) {
    gpu_memory_fence();
    if (slot->signal == SIGNAL_CPU_DONE) {
      break;
    }
  }

  // Memory fence to ensure we see CPU's writes
  gpu_memory_fence();

  // Copy output data back to device
  const char* host_output = static_cast<const char*>(slot->host_output_buffer);
  for (size_t i = 0; i < output_size; i++) {
    device_output[i] = host_output[i];
  }

  // Reset signal to IDLE
  gpu_memory_fence();
  slot->signal = SIGNAL_IDLE;
  gpu_memory_fence();
}

/**
 * @brief Optimized kernel using multiple threads for data copy
 *
 * Uses block of threads to parallelize the memory copy operations.
 * Much faster for large buffers.
 */
__global__ void submit_and_wait_kernel_mt(
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    const char* device_input,
    size_t input_size,
    char* device_output,
    size_t output_size) {

  const int tid = threadIdx.x;
  const int num_threads = blockDim.x;

  char* host_input = static_cast<char*>(slot->host_input_buffer);

  // === Phase 1: Copy input (all threads participate) ===
  for (size_t i = tid; i < input_size; i += num_threads) {
    host_input[i] = device_input[i];
  }

  __syncthreads();

  // Thread 0 sets up descriptor and signals
  if (tid == 0) {
    slot->task.func_ptr = func_ptr;
    slot->task.user_data = user_data;
    slot->task.input_size = input_size;
    slot->task.output_size = output_size;

    gpu_memory_fence();
    slot->signal = SIGNAL_GPU_DATA_READY;
    gpu_memory_fence();
  }

  __syncthreads();

  // === Phase 2: Wait for CPU (only thread 0 polls) ===
  if (tid == 0) {
    while (true) {
      gpu_memory_fence();
      if (slot->signal == SIGNAL_CPU_DONE) {
        break;
      }
    }
    gpu_memory_fence();
  }

  __syncthreads();

  // === Phase 3: Copy output back (all threads participate) ===
  const char* host_output = static_cast<const char*>(slot->host_output_buffer);
  for (size_t i = tid; i < output_size; i += num_threads) {
    device_output[i] = host_output[i];
  }

  __syncthreads();

  // Thread 0 resets signal
  if (tid == 0) {
    gpu_memory_fence();
    slot->signal = SIGNAL_IDLE;
    gpu_memory_fence();
  }
}

// ============================================================================
// Kernel launcher functions (extern "C" for easy linking)
// ============================================================================

extern "C" {

void launch_signal_cpu_kernel(
    cudaStream_t stream,
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    void* device_input,
    size_t input_size) {

  signal_cpu_kernel<<<1, 1, 0, stream>>>(
      slot,
      func_ptr,
      user_data,
      static_cast<const char*>(device_input),
      input_size);
}

void launch_wait_cpu_kernel(
    cudaStream_t stream,
    SyncSlot* slot,
    void* device_output,
    size_t output_size) {

  wait_cpu_kernel<<<1, 1, 0, stream>>>(
      slot,
      static_cast<char*>(device_output),
      output_size);
}

void launch_submit_and_wait_kernel(
    cudaStream_t stream,
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    void* device_input,
    size_t input_size,
    void* device_output,
    size_t output_size) {

  // Choose kernel based on data size
  // For small data, single thread is fine
  // For large data, use multi-threaded version
  const size_t MT_THRESHOLD = 4096;  // 4KB

  if (input_size < MT_THRESHOLD && output_size < MT_THRESHOLD) {
    submit_and_wait_kernel<<<1, 1, 0, stream>>>(
        slot,
        func_ptr,
        user_data,
        static_cast<const char*>(device_input),
        input_size,
        static_cast<char*>(device_output),
        output_size);
  } else {
    // Use 256 threads for larger transfers
    submit_and_wait_kernel_mt<<<1, 256, 0, stream>>>(
        slot,
        func_ptr,
        user_data,
        static_cast<const char*>(device_input),
        input_size,
        static_cast<char*>(device_output),
        output_size);
  }
}

}  // extern "C"

// ============================================================================
// GPUSyncKernelLauncher implementation
// ============================================================================

GPUSyncKernelLauncher::GPUSyncKernelLauncher(SyncSlot* slots, int num_slots)
    : slots_(slots), num_slots_(num_slots) {
}

GPUSyncKernelLauncher::~GPUSyncKernelLauncher() {
  // Nothing to free - slots owned by CPUPollingSyncManager
}

void GPUSyncKernelLauncher::submit_and_wait(
    cudaStream_t stream,
    int slot_id,
    void* func_ptr,
    void* user_data,
    void* input_data,
    size_t input_size,
    void* output_data,
    size_t output_size) {

  if (slot_id < 0 || slot_id >= num_slots_) {
    fprintf(stderr, "GPUSyncKernelLauncher: Invalid slot_id %d\n", slot_id);
    return;
  }

  launch_submit_and_wait_kernel(
      stream,
      &slots_[slot_id],
      func_ptr,
      user_data,
      input_data,
      input_size,
      output_data,
      output_size);
}

void GPUSyncKernelLauncher::submit_async(
    cudaStream_t stream,
    int slot_id,
    void* func_ptr,
    void* user_data,
    void* input_data,
    size_t input_size) {

  if (slot_id < 0 || slot_id >= num_slots_) {
    fprintf(stderr, "GPUSyncKernelLauncher: Invalid slot_id %d\n", slot_id);
    return;
  }

  launch_signal_cpu_kernel(
      stream,
      &slots_[slot_id],
      func_ptr,
      user_data,
      input_data,
      input_size);
}

void GPUSyncKernelLauncher::wait_and_retrieve(
    cudaStream_t stream,
    int slot_id,
    void* output_data,
    size_t output_size) {

  if (slot_id < 0 || slot_id >= num_slots_) {
    fprintf(stderr, "GPUSyncKernelLauncher: Invalid slot_id %d\n", slot_id);
    return;
  }

  launch_wait_cpu_kernel(
      stream,
      &slots_[slot_id],
      output_data,
      output_size);
}

}  // namespace polling_sync
