/**
 * @Description  : CPU-side implementation of polling-based synchronization
 * @Author       : Generated
 * @Date         : 2025-01-20
 * @Version      : 1.0.0
 *
 * Implements the CPU polling thread that:
 * 1. Continuously monitors signal flags in pinned memory
 * 2. When GPU signals data ready, dispatches task to worker function
 * 3. After task completion, signals back to GPU
 */

#include "polling_sync.h"

#include <chrono>
#include <cstdio>
#include <cstring>

#ifdef KTRANSFORMERS_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace polling_sync {

// ============================================================================
// CPU Memory Fence
// ============================================================================

// Ensure memory ordering for CPU-GPU communication
inline void cpu_memory_fence() {
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

// ============================================================================
// CPUPollingSyncManager Implementation
// ============================================================================

CPUPollingSyncManager::CPUPollingSyncManager(
    const PollingSyncConfig& config,
    std::function<void(int, TaskDescriptor*, void*, void*)> worker_func)
    : config_(config),
      worker_func_(worker_func),
      slots_(nullptr),
      running_(false),
      should_stop_(false) {

  allocate_buffers();
}

CPUPollingSyncManager::~CPUPollingSyncManager() {
  stop();
  free_buffers();
}

void CPUPollingSyncManager::allocate_buffers() {
#ifdef KTRANSFORMERS_USE_CUDA
  // Allocate pinned memory for sync slots
  // Pinned memory is accessible by both CPU and GPU
  cudaError_t err = cudaHostAlloc(
      reinterpret_cast<void**>(&slots_),
      sizeof(SyncSlot) * config_.num_slots,
      cudaHostAllocMapped | cudaHostAllocWriteCombined);

  if (err != cudaSuccess) {
    fprintf(stderr, "CPUPollingSyncManager: Failed to allocate pinned memory for slots: %s\n",
            cudaGetErrorString(err));
    slots_ = nullptr;
    return;
  }

  // Initialize slots
  for (int i = 0; i < config_.num_slots; i++) {
    slots_[i].signal = SIGNAL_IDLE;
    slots_[i].slot_id = i;
    memset(&slots_[i].task, 0, sizeof(TaskDescriptor));
    slots_[i].host_input_buffer = nullptr;
    slots_[i].host_output_buffer = nullptr;
  }

  // Allocate input/output buffers for each slot
  input_buffers_.resize(config_.num_slots);
  output_buffers_.resize(config_.num_slots);

  for (int i = 0; i < config_.num_slots; i++) {
    // Input buffer (GPU writes, CPU reads)
    err = cudaHostAlloc(
        &input_buffers_[i],
        config_.input_buffer_size,
        cudaHostAllocMapped);

    if (err != cudaSuccess) {
      fprintf(stderr, "CPUPollingSyncManager: Failed to allocate input buffer %d: %s\n",
              i, cudaGetErrorString(err));
      continue;
    }

    // Output buffer (CPU writes, GPU reads)
    err = cudaHostAlloc(
        &output_buffers_[i],
        config_.output_buffer_size,
        cudaHostAllocMapped);

    if (err != cudaSuccess) {
      fprintf(stderr, "CPUPollingSyncManager: Failed to allocate output buffer %d: %s\n",
              i, cudaGetErrorString(err));
      continue;
    }

    // Set buffer pointers in slots
    slots_[i].host_input_buffer = input_buffers_[i];
    slots_[i].host_output_buffer = output_buffers_[i];
  }

  printf("CPUPollingSyncManager: Allocated %d slots, input=%zu bytes, output=%zu bytes each\n",
         config_.num_slots, config_.input_buffer_size, config_.output_buffer_size);

#else
  // Non-CUDA fallback: use regular aligned memory
  slots_ = static_cast<SyncSlot*>(aligned_alloc(CACHE_LINE_SIZE,
      sizeof(SyncSlot) * config_.num_slots));

  if (!slots_) {
    fprintf(stderr, "CPUPollingSyncManager: Failed to allocate memory for slots\n");
    return;
  }

  // Initialize slots
  for (int i = 0; i < config_.num_slots; i++) {
    slots_[i].signal = SIGNAL_IDLE;
    slots_[i].slot_id = i;
    memset(&slots_[i].task, 0, sizeof(TaskDescriptor));
  }

  // Allocate buffers
  input_buffers_.resize(config_.num_slots);
  output_buffers_.resize(config_.num_slots);

  for (int i = 0; i < config_.num_slots; i++) {
    input_buffers_[i] = aligned_alloc(CACHE_LINE_SIZE, config_.input_buffer_size);
    output_buffers_[i] = aligned_alloc(CACHE_LINE_SIZE, config_.output_buffer_size);
    slots_[i].host_input_buffer = input_buffers_[i];
    slots_[i].host_output_buffer = output_buffers_[i];
  }
#endif
}

void CPUPollingSyncManager::free_buffers() {
#ifdef KTRANSFORMERS_USE_CUDA
  // Free buffers
  for (int i = 0; i < config_.num_slots; i++) {
    if (input_buffers_[i]) {
      cudaFreeHost(input_buffers_[i]);
    }
    if (output_buffers_[i]) {
      cudaFreeHost(output_buffers_[i]);
    }
  }

  // Free slots
  if (slots_) {
    cudaFreeHost(slots_);
    slots_ = nullptr;
  }
#else
  for (int i = 0; i < config_.num_slots; i++) {
    if (input_buffers_[i]) free(input_buffers_[i]);
    if (output_buffers_[i]) free(output_buffers_[i]);
  }
  if (slots_) {
    free(slots_);
    slots_ = nullptr;
  }
#endif
}

void CPUPollingSyncManager::start() {
  if (running_.load(std::memory_order_acquire)) {
    return;  // Already running
  }

  if (!slots_) {
    fprintf(stderr, "CPUPollingSyncManager: Cannot start - slots not allocated\n");
    return;
  }

  should_stop_.store(false, std::memory_order_release);
  running_.store(true, std::memory_order_release);

  polling_thread_ = std::thread(&CPUPollingSyncManager::polling_loop, this);

  printf("CPUPollingSyncManager: Polling thread started\n");
}

void CPUPollingSyncManager::stop() {
  if (!running_.load(std::memory_order_acquire)) {
    return;  // Not running
  }

  // Signal shutdown
  should_stop_.store(true, std::memory_order_release);

  // Also set shutdown signal on all slots to wake up any waiting
  for (int i = 0; i < config_.num_slots; i++) {
    slots_[i].signal = SIGNAL_SHUTDOWN;
  }
  cpu_memory_fence();

  // Wait for thread to finish
  if (polling_thread_.joinable()) {
    polling_thread_.join();
  }

  running_.store(false, std::memory_order_release);
  printf("CPUPollingSyncManager: Polling thread stopped\n");
}

void CPUPollingSyncManager::polling_loop() {
  printf("CPUPollingSyncManager: Polling loop started (interval=%d ns)\n",
         config_.polling_interval_ns);

  while (!should_stop_.load(std::memory_order_acquire)) {
    bool found_work = false;

    // Check all slots
    for (int i = 0; i < config_.num_slots; i++) {
      // Memory fence before reading signal
      cpu_memory_fence();

      int32_t sig = slots_[i].signal;

      if (sig == SIGNAL_GPU_DATA_READY) {
        found_work = true;

        // Memory fence to ensure we see all GPU writes
        cpu_memory_fence();

        // Get task info
        TaskDescriptor* task = &slots_[i].task;
        void* input = slots_[i].host_input_buffer;
        void* output = slots_[i].host_output_buffer;

        // Call worker function
        // The worker function should:
        // 1. Parse the task descriptor
        // 2. Read input data
        // 3. Perform computation
        // 4. Write output data
        if (worker_func_) {
          worker_func_(i, task, input, output);
        }

        // Memory fence to ensure all writes are visible
        cpu_memory_fence();

        // Signal GPU that CPU is done
        slots_[i].signal = SIGNAL_CPU_DONE;

        // Memory fence to ensure signal write is visible
        cpu_memory_fence();
      }
    }

    // If no work was found and we have a polling interval, sleep
    if (!found_work && config_.polling_interval_ns > 0) {
      std::this_thread::sleep_for(std::chrono::nanoseconds(config_.polling_interval_ns));
    }
    // If polling_interval_ns == 0, busy wait for lowest latency
  }

  printf("CPUPollingSyncManager: Polling loop exited\n");
}

}  // namespace polling_sync
