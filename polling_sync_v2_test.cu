/**
 * @Description  : Test for polling sync v2 (optimized version)
 * @Date         : 2025-01-21
 *
 * Compile:
 *   nvcc -o polling_sync_v2_test polling_sync_v2_test.cu -lpthread -O3
 *
 * Run:
 *   ./polling_sync_v2_test
 */

#include "polling_sync_v2.cuh"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

using namespace polling_sync_v2;

// ============================================================================
// CPU Polling Thread
// ============================================================================

class CPUPoller {
public:
    using WorkerFunc = void (*)(void* user_data, void* input, void* output);

    CPUPoller(SyncSlot* slot, void* h_input, void* h_output, WorkerFunc func)
        : slot_(slot), h_input_(h_input), h_output_(h_output),
          worker_func_(func), running_(false), should_stop_(false) {}

    void start() {
        should_stop_ = false;
        running_ = true;
        thread_ = std::thread(&CPUPoller::poll_loop, this);
    }

    void stop() {
        should_stop_ = true;
        // 设置 shutdown 信号以唤醒轮询
        slot_->signal = SIGNAL_CPU_DONE;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (thread_.joinable()) {
            thread_.join();
        }
        running_ = false;
    }

private:
    void poll_loop() {
        while (!should_stop_) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            int32_t sig = slot_->signal;

            if (sig == SIGNAL_GPU_DATA_READY) {
                std::atomic_thread_fence(std::memory_order_seq_cst);

                // 执行用户的 worker 函数
                if (worker_func_) {
                    worker_func_(slot_->user_data, h_input_, h_output_);
                }

                std::atomic_thread_fence(std::memory_order_seq_cst);
                slot_->signal = SIGNAL_CPU_DONE;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
        }
    }

    SyncSlot* slot_;
    void* h_input_;
    void* h_output_;
    WorkerFunc worker_func_;
    std::thread thread_;
    std::atomic<bool> running_;
    std::atomic<bool> should_stop_;
};

// ============================================================================
// Tests
// ============================================================================

// Test: 基础功能测试
void test_basic() {
    printf("\n=== Test: Basic Functionality (v2) ===\n");

    const int NUM_FLOATS = 1024;
    const size_t DATA_SIZE = NUM_FLOATS * sizeof(float);

    // 1. 分配内存
    SyncSlot* slot;
    create_sync_slot(&slot);

    float* h_input;
    float* h_output;
    cudaHostAlloc(&h_input, DATA_SIZE, cudaHostAllocDefault);
    cudaHostAlloc(&h_output, DATA_SIZE, cudaHostAllocDefault);

    float* d_input;
    float* d_output;
    cudaMalloc(&d_input, DATA_SIZE);
    cudaMalloc(&d_output, DATA_SIZE);

    // 2. 初始化输入数据
    float* init_data = new float[NUM_FLOATS];
    for (int i = 0; i < NUM_FLOATS; i++) {
        init_data[i] = static_cast<float>(i);
    }
    cudaMemcpy(d_input, init_data, DATA_SIZE, cudaMemcpyHostToDevice);

    // 3. 启动 CPU poller (worker: 每个 float 乘以 2)
    size_t count = NUM_FLOATS;
    CPUPoller poller(slot, h_input, h_output,
        [](void* user_data, void* input, void* output) {
            size_t n = *reinterpret_cast<size_t*>(user_data);
            float* in = reinterpret_cast<float*>(input);
            float* out = reinterpret_cast<float*>(output);
            for (size_t i = 0; i < n; i++) {
                out[i] = in[i] * 2.0f;
            }
        }
    );
    poller.start();

    // 4. 提交任务
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    submit_and_wait(stream, slot, &count,
                    d_input, h_input, DATA_SIZE,
                    d_output, h_output, DATA_SIZE);

    cudaStreamSynchronize(stream);

    // 5. 验证结果
    float* result = new float[NUM_FLOATS];
    cudaMemcpy(result, d_output, DATA_SIZE, cudaMemcpyDeviceToHost);

    bool pass = true;
    for (int i = 0; i < NUM_FLOATS; i++) {
        float expected = init_data[i] * 2.0f;
        if (std::abs(result[i] - expected) > 1e-5) {
            printf("FAIL at index %d: expected %f, got %f\n", i, expected, result[i]);
            pass = false;
            break;
        }
    }
    if (pass) {
        printf("PASS: All %d elements verified!\n", NUM_FLOATS);
    }

    // 6. 清理
    poller.stop();
    cudaStreamDestroy(stream);
    destroy_sync_slot(slot);
    cudaFreeHost(h_input);
    cudaFreeHost(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
    delete[] init_data;
    delete[] result;
}

// Test: 延迟测试（仅信号同步）
void test_latency_signal_only() {
    printf("\n=== Test: Latency (signal only, v2) ===\n");

    const int NUM_ITERS = 1000;

    SyncSlot* slot;
    create_sync_slot(&slot);

    volatile int counter = 0;
    CPUPoller poller(slot, nullptr, nullptr,
        [](void* user_data, void* input, void* output) {
            volatile int* p = reinterpret_cast<volatile int*>(user_data);
            if (p) (*p)++;
        }
    );
    poller.start();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Warmup
    for (int i = 0; i < 10; i++) {
        signal_and_wait_only(stream, slot, (void*)&counter);
        cudaStreamSynchronize(stream);
    }
    counter = 0;

    // Measure
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERS; i++) {
        signal_and_wait_only(stream, slot, (void*)&counter);
        cudaStreamSynchronize(stream);
    }
    auto end = std::chrono::high_resolution_clock::now();

    double avg_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count()
                    / static_cast<double>(NUM_ITERS);

    printf("Polling v2 (signal only): %.2f us\n", avg_us);
    printf("Counter: %d (expected %d)\n", counter, NUM_ITERS);

    poller.stop();
    cudaStreamDestroy(stream);
    destroy_sync_slot(slot);
}

// Test: 延迟测试（带数据拷贝）
void test_latency_with_copy() {
    printf("\n=== Test: Latency (with 64B copy, v2) ===\n");

    const int NUM_ITERS = 1000;
    const size_t DATA_SIZE = 64;

    SyncSlot* slot;
    create_sync_slot(&slot);

    char* h_input;
    char* h_output;
    cudaHostAlloc(&h_input, DATA_SIZE, cudaHostAllocDefault);
    cudaHostAlloc(&h_output, DATA_SIZE, cudaHostAllocDefault);

    char* d_input;
    char* d_output;
    cudaMalloc(&d_input, DATA_SIZE);
    cudaMalloc(&d_output, DATA_SIZE);

    CPUPoller poller(slot, h_input, h_output,
        [](void* user_data, void* input, void* output) {
            memcpy(output, input, 64);
        }
    );
    poller.start();

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Warmup
    for (int i = 0; i < 10; i++) {
        submit_and_wait(stream, slot, nullptr,
                        d_input, h_input, DATA_SIZE,
                        d_output, h_output, DATA_SIZE);
        cudaStreamSynchronize(stream);
    }

    // Measure
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERS; i++) {
        submit_and_wait(stream, slot, nullptr,
                        d_input, h_input, DATA_SIZE,
                        d_output, h_output, DATA_SIZE);
        cudaStreamSynchronize(stream);
    }
    auto end = std::chrono::high_resolution_clock::now();

    double avg_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count()
                    / static_cast<double>(NUM_ITERS);

    printf("Polling v2 (with 64B copy): %.2f us\n", avg_us);

    poller.stop();
    cudaStreamDestroy(stream);
    destroy_sync_slot(slot);
    cudaFreeHost(h_input);
    cudaFreeHost(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
}

// Test: 对比 cudaLaunchHostFunc
void test_compare_cudalaunchhostfunc() {
    printf("\n=== Test: Compare with cudaLaunchHostFunc ===\n");

    const int NUM_ITERS = 1000;

    // ---- cudaLaunchHostFunc (signal only) ----
    volatile int counter1 = 0;
    auto host_func = [](void* data) {
        volatile int* p = reinterpret_cast<volatile int*>(data);
        (*p)++;
    };

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    for (int i = 0; i < 10; i++) {
        cudaLaunchHostFunc(stream, host_func, (void*)&counter1);
        cudaStreamSynchronize(stream);
    }
    counter1 = 0;

    auto start1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERS; i++) {
        cudaLaunchHostFunc(stream, host_func, (void*)&counter1);
        cudaStreamSynchronize(stream);
    }
    auto end1 = std::chrono::high_resolution_clock::now();
    double avg1 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start1).count()
                  / static_cast<double>(NUM_ITERS);
    printf("cudaLaunchHostFunc (signal only): %.2f us\n", avg1);

    // ---- cudaLaunchHostFunc + cudaMemcpyAsync (with 64B copy) ----
    const size_t DATA_SIZE = 64;
    char* h_in;
    char* h_out;
    char* d_in;
    char* d_out;
    cudaHostAlloc(&h_in, DATA_SIZE, cudaHostAllocDefault);
    cudaHostAlloc(&h_out, DATA_SIZE, cudaHostAllocDefault);
    cudaMalloc(&d_in, DATA_SIZE);
    cudaMalloc(&d_out, DATA_SIZE);

    struct CopyArgs { void* in; void* out; size_t size; };
    CopyArgs args = {h_in, h_out, DATA_SIZE};
    auto copy_func = [](void* data) {
        CopyArgs* a = reinterpret_cast<CopyArgs*>(data);
        memcpy(a->out, a->in, a->size);
    };

    for (int i = 0; i < 10; i++) {
        cudaMemcpyAsync(h_in, d_in, DATA_SIZE, cudaMemcpyDeviceToHost, stream);
        cudaLaunchHostFunc(stream, copy_func, &args);
        cudaMemcpyAsync(d_out, h_out, DATA_SIZE, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    auto start2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERS; i++) {
        cudaMemcpyAsync(h_in, d_in, DATA_SIZE, cudaMemcpyDeviceToHost, stream);
        cudaLaunchHostFunc(stream, copy_func, &args);
        cudaMemcpyAsync(d_out, h_out, DATA_SIZE, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }
    auto end2 = std::chrono::high_resolution_clock::now();
    double avg2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2).count()
                  / static_cast<double>(NUM_ITERS);
    printf("cudaLaunchHostFunc + cudaMemcpyAsync (64B): %.2f us\n", avg2);

    cudaStreamDestroy(stream);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    cudaFree(d_in);
    cudaFree(d_out);
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("Polling Sync v2 Test\n");
    printf("====================\n");

    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        printf("No CUDA devices found!\n");
        return 1;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Device: %s\n", prop.name);

    test_basic();

    printf("\n========== LATENCY COMPARISON ==========\n");
    test_compare_cudalaunchhostfunc();
    test_latency_signal_only();
    test_latency_with_copy();

    printf("\n=== All tests completed ===\n");
    return 0;
}
