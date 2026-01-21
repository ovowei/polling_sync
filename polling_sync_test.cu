/**
 * @Description  : Test for polling-based CPU-GPU synchronization
 * @Author       : Generated
 * @Date         : 2025-01-20
 * @Version      : 1.0.0
 *
 * Compile:
 *   nvcc -o polling_sync_test polling_sync_test.cu polling_sync.cu polling_sync.cpp \
 *        -DKTRANSFORMERS_USE_CUDA -lpthread
 *
 * Run:
 *   ./polling_sync_test
 */

#include "polling_sync.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <thread>

using namespace polling_sync;

// Simple CPU function that doubles each float in the input
void cpu_double_floats(void* input, void* output, void* user_data) {
  size_t count = *reinterpret_cast<size_t*>(user_data);
  float* in = reinterpret_cast<float*>(input);
  float* out = reinterpret_cast<float*>(output);

  for (size_t i = 0; i < count; i++) {
    out[i] = in[i] * 2.0f;
  }
}

// Test basic functionality
void test_basic() {
  printf("\n=== Test: Basic Functionality ===\n");

  const int NUM_ELEMENTS = 1024;
  const size_t DATA_SIZE = NUM_ELEMENTS * sizeof(float);

  // Configure
  PollingSyncConfig config;
  config.num_slots = 1;
  config.input_buffer_size = DATA_SIZE;
  config.output_buffer_size = DATA_SIZE;
  config.polling_interval_ns = 0;  // busy wait

  // User data (element count)
  size_t count = NUM_ELEMENTS;

  // Create CPU manager with worker function
  CPUPollingSyncManager cpu_manager(config, [&count](int slot_id, TaskDescriptor* task, void* input, void* output) {
    printf("CPU: Received task on slot %d, input_size=%zu\n", slot_id, task->input_size);

    // Call the actual function
    auto func = reinterpret_cast<void(*)(void*, void*, void*)>(task->func_ptr);
    func(input, output, task->user_data);

    printf("CPU: Task completed on slot %d\n", slot_id);
  });

  // Start polling thread
  cpu_manager.start();

  // Create GPU launcher
  GPUSyncKernelLauncher gpu_launcher(cpu_manager.get_device_slots(), config.num_slots);

  // Allocate device memory
  float* d_input;
  float* d_output;
  cudaMalloc(&d_input, DATA_SIZE);
  cudaMalloc(&d_output, DATA_SIZE);

  // Initialize input data on host and copy to device
  float* h_input = new float[NUM_ELEMENTS];
  float* h_output = new float[NUM_ELEMENTS];

  for (int i = 0; i < NUM_ELEMENTS; i++) {
    h_input[i] = static_cast<float>(i);
  }

  cudaMemcpy(d_input, h_input, DATA_SIZE, cudaMemcpyHostToDevice);

  // Create stream
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  printf("GPU: Submitting task...\n");

  // Submit task via polling sync
  gpu_launcher.submit_and_wait(
      stream,
      0,  // slot_id
      reinterpret_cast<void*>(cpu_double_floats),
      &count,
      d_input,
      DATA_SIZE,
      d_output,
      DATA_SIZE);

  // Synchronize stream
  cudaStreamSynchronize(stream);

  printf("GPU: Task completed, copying result back...\n");

  // Copy result back
  cudaMemcpy(h_output, d_output, DATA_SIZE, cudaMemcpyDeviceToHost);

  // Verify result
  bool success = true;
  for (int i = 0; i < NUM_ELEMENTS; i++) {
    float expected = h_input[i] * 2.0f;
    if (std::abs(h_output[i] - expected) > 1e-5) {
      printf("Mismatch at index %d: expected %f, got %f\n", i, expected, h_output[i]);
      success = false;
      break;
    }
  }

  if (success) {
    printf("PASS: All %d elements verified correctly!\n", NUM_ELEMENTS);
  } else {
    printf("FAIL: Verification failed!\n");
  }

  // Cleanup
  cpu_manager.stop();
  cudaStreamDestroy(stream);
  cudaFree(d_input);
  cudaFree(d_output);
  delete[] h_input;
  delete[] h_output;
}

// Test latency - polling sync (NO data copy, just signal round-trip)
void test_latency_polling_no_copy() {
  printf("\n=== Test: Polling Sync Latency (signal only, no memcpy) ===\n");

  const int NUM_ITERATIONS = 1000;

  // Configure with minimal buffer
  PollingSyncConfig config;
  config.num_slots = 1;
  config.input_buffer_size = 64;
  config.output_buffer_size = 64;
  config.polling_interval_ns = 0;

  // Counter to verify it works
  volatile int counter = 0;

  // Worker just increments counter - same as cudaLaunchHostFunc test
  CPUPollingSyncManager cpu_manager(config, [](int slot_id, TaskDescriptor* task, void* input, void* output) {
    volatile int* p = reinterpret_cast<volatile int*>(task->user_data);
    if (p) (*p)++;
  });

  cpu_manager.start();
  GPUSyncKernelLauncher gpu_launcher(cpu_manager.get_device_slots(), config.num_slots);

  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // Warmup
  for (int i = 0; i < 10; i++) {
    gpu_launcher.submit_and_wait(stream, 0, nullptr, (void*)&counter, nullptr, 0, nullptr, 0);
    cudaStreamSynchronize(stream);
  }
  counter = 0;

  // Measure latency
  auto start = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < NUM_ITERATIONS; i++) {
    gpu_launcher.submit_and_wait(stream, 0, nullptr, (void*)&counter, nullptr, 0, nullptr, 0);
    cudaStreamSynchronize(stream);
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  double avg_latency_us = static_cast<double>(duration.count()) / NUM_ITERATIONS;
  printf("Polling sync (signal only) average latency: %.2f us\n", avg_latency_us);

  if (counter != NUM_ITERATIONS) {
    printf("Warning: counter mismatch: %d vs %d\n", counter, NUM_ITERATIONS);
  }

  // Cleanup
  cpu_manager.stop();
  cudaStreamDestroy(stream);
}

// Test latency - polling sync WITH data copy
void test_latency_polling_with_copy() {
  printf("\n=== Test: Polling Sync Latency (with 64B memcpy) ===\n");

  const int NUM_ITERATIONS = 1000;
  const size_t DATA_SIZE = 64;

  // Configure
  PollingSyncConfig config;
  config.num_slots = 1;
  config.input_buffer_size = DATA_SIZE;
  config.output_buffer_size = DATA_SIZE;
  config.polling_interval_ns = 0;

  // Worker copies input to output
  CPUPollingSyncManager cpu_manager(config, [](int slot_id, TaskDescriptor* task, void* input, void* output) {
    memcpy(output, input, task->input_size);
  });

  cpu_manager.start();
  GPUSyncKernelLauncher gpu_launcher(cpu_manager.get_device_slots(), config.num_slots);

  // Allocate device memory
  char* d_input;
  char* d_output;
  cudaMalloc(&d_input, DATA_SIZE);
  cudaMalloc(&d_output, DATA_SIZE);

  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // Warmup
  for (int i = 0; i < 10; i++) {
    gpu_launcher.submit_and_wait(stream, 0, nullptr, nullptr, d_input, DATA_SIZE, d_output, DATA_SIZE);
    cudaStreamSynchronize(stream);
  }

  // Measure latency
  auto start = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < NUM_ITERATIONS; i++) {
    gpu_launcher.submit_and_wait(stream, 0, nullptr, nullptr, d_input, DATA_SIZE, d_output, DATA_SIZE);
    cudaStreamSynchronize(stream);
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  double avg_latency_us = static_cast<double>(duration.count()) / NUM_ITERATIONS;
  printf("Polling sync (with 64B copy) average latency: %.2f us\n", avg_latency_us);

  // Cleanup
  cpu_manager.stop();
  cudaStreamDestroy(stream);
  cudaFree(d_input);
  cudaFree(d_output);
}

// Compare with cudaLaunchHostFunc (signal only)
void test_cudalaunchhostfunc_signal_only() {
  printf("\n=== Test: cudaLaunchHostFunc (signal only) ===\n");

  const int NUM_ITERATIONS = 1000;

  // Test data
  volatile int counter = 0;

  // Host function for cudaLaunchHostFunc
  auto host_func = [](void* data) {
    volatile int* p = reinterpret_cast<volatile int*>(data);
    (*p)++;
  };

  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // Warmup
  for (int i = 0; i < 10; i++) {
    cudaLaunchHostFunc(stream, host_func, (void*)&counter);
    cudaStreamSynchronize(stream);
  }
  counter = 0;

  // Measure cudaLaunchHostFunc latency
  auto start = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < NUM_ITERATIONS; i++) {
    cudaLaunchHostFunc(stream, host_func, (void*)&counter);
    cudaStreamSynchronize(stream);
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  double avg_latency_us = static_cast<double>(duration.count()) / NUM_ITERATIONS;
  printf("cudaLaunchHostFunc (signal only) average latency: %.2f us\n", avg_latency_us);

  if (counter != NUM_ITERATIONS) {
    printf("Warning: counter mismatch: %d vs %d\n", counter, NUM_ITERATIONS);
  }

  cudaStreamDestroy(stream);
}

// Structure for cudaLaunchHostFunc with data copy test
struct HostFuncCopyArgs {
  void* pinned_input;
  void* pinned_output;
  size_t size;
};

// Compare with cudaLaunchHostFunc (with data copy using cudaMemcpyAsync)
void test_cudalaunchhostfunc_with_copy() {
  printf("\n=== Test: cudaLaunchHostFunc + cudaMemcpyAsync (with 64B copy) ===\n");

  const int NUM_ITERATIONS = 1000;
  const size_t DATA_SIZE = 64;

  // Allocate pinned and device memory
  char* h_input;
  char* h_output;
  char* d_input;
  char* d_output;

  cudaHostAlloc(&h_input, DATA_SIZE, cudaHostAllocDefault);
  cudaHostAlloc(&h_output, DATA_SIZE, cudaHostAllocDefault);
  cudaMalloc(&d_input, DATA_SIZE);
  cudaMalloc(&d_output, DATA_SIZE);

  HostFuncCopyArgs args = {h_input, h_output, DATA_SIZE};

  // Host function that does memcpy
  auto host_func = [](void* data) {
    HostFuncCopyArgs* a = reinterpret_cast<HostFuncCopyArgs*>(data);
    memcpy(a->pinned_output, a->pinned_input, a->size);
  };

  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // Warmup
  for (int i = 0; i < 10; i++) {
    cudaMemcpyAsync(h_input, d_input, DATA_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaLaunchHostFunc(stream, host_func, &args);
    cudaMemcpyAsync(d_output, h_output, DATA_SIZE, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
  }

  // Measure
  auto start = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < NUM_ITERATIONS; i++) {
    // D2H copy
    cudaMemcpyAsync(h_input, d_input, DATA_SIZE, cudaMemcpyDeviceToHost, stream);
    // CPU processing
    cudaLaunchHostFunc(stream, host_func, &args);
    // H2D copy
    cudaMemcpyAsync(d_output, h_output, DATA_SIZE, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  double avg_latency_us = static_cast<double>(duration.count()) / NUM_ITERATIONS;
  printf("cudaLaunchHostFunc + cudaMemcpyAsync (64B) average latency: %.2f us\n", avg_latency_us);

  // Cleanup
  cudaStreamDestroy(stream);
  cudaFreeHost(h_input);
  cudaFreeHost(h_output);
  cudaFree(d_input);
  cudaFree(d_output);
}

int main() {
  printf("Polling Sync Test\n");
  printf("================\n");

  // Check CUDA
  int device_count;
  cudaGetDeviceCount(&device_count);
  if (device_count == 0) {
    printf("No CUDA devices found!\n");
    return 1;
  }

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  printf("Using device: %s\n", prop.name);

  // Run tests
  test_basic();

  printf("\n========== LATENCY COMPARISON ==========\n");

  // Fair comparison: signal only (no data copy)
  test_cudalaunchhostfunc_signal_only();
  test_latency_polling_no_copy();

  // Fair comparison: with data copy
  test_cudalaunchhostfunc_with_copy();
  test_latency_polling_with_copy();

  printf("\n=== All tests completed ===\n");
  return 0;
}
