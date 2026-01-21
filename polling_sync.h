/**
 * @Description  : Polling-based CPU-GPU synchronization
 * @Author       : Generated
 * @Date         : 2025-01-20
 * @Version      : 1.0.0
 *
 * This implements a low-latency polling-based synchronization mechanism between
 * CPU and GPU, replacing cudaLaunchHostFunc/cudaStreamSynchronize with direct
 * memory polling for reduced latency.
 *
 * Protocol:
 *   1. GPU copies data to host buffer, sets signal to GPU_DATA_READY
 *   2. CPU polls signal, sees GPU_DATA_READY, processes data
 *   3. CPU writes result to host buffer, sets signal to CPU_DONE
 *   4. GPU polls signal, sees CPU_DONE, copies result back to device
 *   5. GPU sets signal to IDLE for next round
 *
 * Memory Layout (per task slot):
 *   - Signal flag (volatile, cache-line aligned)
 *   - Task descriptor (function pointer, parameter pointers)
 *   - Input buffer (GPU -> CPU data)
 *   - Output buffer (CPU -> GPU data)
 */

#ifndef CPUINFER_POLLING_SYNC_H
#define CPUINFER_POLLING_SYNC_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

#ifdef KTRANSFORMERS_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace polling_sync {

// Signal states for CPU-GPU coordination
enum SignalState : int32_t {
  SIGNAL_IDLE = 0,           // Initial state, slot is free
  SIGNAL_GPU_DATA_READY = 1, // GPU has written data, CPU should process
  SIGNAL_CPU_DONE = 2,       // CPU has finished, GPU should copy result
  SIGNAL_SHUTDOWN = 3,       // Shutdown signal for CPU polling thread
};

// Cache line size for alignment
constexpr size_t CACHE_LINE_SIZE = 64;

// Task descriptor passed from GPU to CPU
struct alignas(CACHE_LINE_SIZE) TaskDescriptor {
  // Function signature: void (*func)(void* input, void* output, void* user_data)
  void* func_ptr;
  void* user_data;

  // Buffer info
  size_t input_size;
  size_t output_size;

  // Padding to cache line
  char _padding[CACHE_LINE_SIZE - sizeof(void*) * 2 - sizeof(size_t) * 2];
};

// Per-slot control structure (must be in pinned memory for GPU access)
struct alignas(CACHE_LINE_SIZE) SyncSlot {
  volatile int32_t signal;  // SignalState, accessed by both CPU and GPU
  int32_t slot_id;
  char _padding[CACHE_LINE_SIZE - sizeof(int32_t) * 2];

  TaskDescriptor task;

  // Buffers are allocated separately and pointed to by device
  void* host_input_buffer;
  void* host_output_buffer;
};

// Configuration for PollingSync
struct PollingSyncConfig {
  int num_slots;           // Number of concurrent task slots
  size_t input_buffer_size;  // Max input buffer size per slot
  size_t output_buffer_size; // Max output buffer size per slot
  int polling_interval_ns;   // Polling interval in nanoseconds (0 = busy wait)
};

/**
 * @brief CPU-side polling synchronization manager
 *
 * Manages the CPU polling thread and task execution. The polling thread
 * continuously checks signal flags and dispatches tasks to the worker pool.
 */
class CPUPollingSyncManager {
 public:
  /**
   * @brief Construct CPU polling sync manager
   * @param config Configuration parameters
   * @param worker_func Function to call when task is ready
   *                    Signature: void(int slot_id, TaskDescriptor* task,
   *                                    void* input, void* output)
   */
  CPUPollingSyncManager(
      const PollingSyncConfig& config,
      std::function<void(int, TaskDescriptor*, void*, void*)> worker_func);

  ~CPUPollingSyncManager();

  // Disable copy/move
  CPUPollingSyncManager(const CPUPollingSyncManager&) = delete;
  CPUPollingSyncManager& operator=(const CPUPollingSyncManager&) = delete;

  /**
   * @brief Get pointer to sync slots (for GPU to access)
   * @return Pointer to array of SyncSlots in pinned memory
   */
  SyncSlot* get_slots() { return slots_; }

  /**
   * @brief Get device-accessible pointer to sync slots
   * @return Device pointer to slots (same as host for UVA/pinned memory)
   */
  SyncSlot* get_device_slots() { return slots_; }

  /**
   * @brief Get number of slots
   */
  int get_num_slots() const { return config_.num_slots; }

  /**
   * @brief Start the polling thread
   */
  void start();

  /**
   * @brief Stop the polling thread
   */
  void stop();

  /**
   * @brief Check if polling thread is running
   */
  bool is_running() const { return running_.load(std::memory_order_acquire); }

 private:
  void polling_loop();
  void allocate_buffers();
  void free_buffers();

  PollingSyncConfig config_;
  std::function<void(int, TaskDescriptor*, void*, void*)> worker_func_;

  // Pinned memory for slots (accessible by both CPU and GPU)
  SyncSlot* slots_;

  // Per-slot buffers (in pinned memory)
  std::vector<void*> input_buffers_;
  std::vector<void*> output_buffers_;

  // Polling thread
  std::thread polling_thread_;
  std::atomic<bool> running_;
  std::atomic<bool> should_stop_;
};

#ifdef KTRANSFORMERS_USE_CUDA

/**
 * @brief GPU-side synchronization kernel launcher
 *
 * Provides CUDA kernels for:
 * 1. Copying data to host and signaling CPU
 * 2. Waiting for CPU completion and copying result back
 */
class GPUSyncKernelLauncher {
 public:
  /**
   * @brief Initialize with sync slots
   * @param slots Pointer to SyncSlots (must be in pinned/mapped memory)
   * @param num_slots Number of slots
   */
  GPUSyncKernelLauncher(SyncSlot* slots, int num_slots);

  ~GPUSyncKernelLauncher();

  /**
   * @brief Submit a task to CPU via polling sync
   *
   * This launches a kernel that:
   * 1. Copies input_data to the host input buffer
   * 2. Sets up the task descriptor
   * 3. Signals CPU (sets signal to GPU_DATA_READY)
   * 4. Waits for CPU to complete (polls for CPU_DONE)
   * 5. Copies output back to device
   *
   * @param stream CUDA stream to launch on
   * @param slot_id Which slot to use (for pipelining)
   * @param func_ptr Function pointer for CPU to call
   * @param user_data User data pointer
   * @param input_data Device pointer to input data
   * @param input_size Size of input data in bytes
   * @param output_data Device pointer to store output
   * @param output_size Size of output data in bytes
   */
  void submit_and_wait(
      cudaStream_t stream,
      int slot_id,
      void* func_ptr,
      void* user_data,
      void* input_data,
      size_t input_size,
      void* output_data,
      size_t output_size);

  /**
   * @brief Submit task to CPU (async, returns immediately after signaling)
   *
   * Only does steps 1-3 (copy and signal). Must call wait_and_retrieve later.
   */
  void submit_async(
      cudaStream_t stream,
      int slot_id,
      void* func_ptr,
      void* user_data,
      void* input_data,
      size_t input_size);

  /**
   * @brief Wait for CPU and retrieve result (async from previous submit_async)
   *
   * Does steps 4-5 (wait and copy back).
   */
  void wait_and_retrieve(
      cudaStream_t stream,
      int slot_id,
      void* output_data,
      size_t output_size);

 private:
  SyncSlot* slots_;
  int num_slots_;
};

// CUDA kernel declarations (implemented in polling_sync.cu)
extern "C" {

/**
 * @brief Kernel to copy data to host and signal CPU
 *
 * @param slot Pointer to the SyncSlot
 * @param func_ptr Function pointer for CPU
 * @param user_data User data pointer
 * @param device_input Device input data
 * @param input_size Input size in bytes
 */
void launch_signal_cpu_kernel(
    cudaStream_t stream,
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    void* device_input,
    size_t input_size);

/**
 * @brief Kernel to wait for CPU completion and copy result back
 *
 * @param slot Pointer to the SyncSlot
 * @param device_output Device output buffer
 * @param output_size Output size in bytes
 */
void launch_wait_cpu_kernel(
    cudaStream_t stream,
    SyncSlot* slot,
    void* device_output,
    size_t output_size);

/**
 * @brief Combined kernel: signal CPU, wait, and retrieve result
 */
void launch_submit_and_wait_kernel(
    cudaStream_t stream,
    SyncSlot* slot,
    void* func_ptr,
    void* user_data,
    void* device_input,
    size_t input_size,
    void* device_output,
    size_t output_size);

}  // extern "C"

#endif  // KTRANSFORMERS_USE_CUDA

}  // namespace polling_sync

#endif  // CPUINFER_POLLING_SYNC_H
