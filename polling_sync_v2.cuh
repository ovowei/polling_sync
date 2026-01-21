/**
 * @Description  : Polling-based CPU-GPU synchronization v2 (optimized)
 * @Date         : 2025-01-21
 *
 * 优化版本：
 * - 数据传输使用 cudaMemcpyAsync (DMA)
 * - Kernel 只负责信号同步（设置信号 + 等待）
 * - 合并 signal 和 wait 到一个 kernel
 */

#ifndef POLLING_SYNC_V2_CUH
#define POLLING_SYNC_V2_CUH

#include <cuda_runtime.h>
#include <cstdint>

namespace polling_sync_v2 {

// 信号状态
enum SignalState : int32_t {
    SIGNAL_IDLE = 0,
    SIGNAL_GPU_DATA_READY = 1,
    SIGNAL_CPU_DONE = 2,
};

// 同步槽（必须在 pinned memory 中）
struct alignas(64) SyncSlot {
    volatile int32_t signal;
    void* user_data;        // 传给 CPU 的用户数据
    char _padding[64 - sizeof(int32_t) - sizeof(void*)];
};

// ============================================================================
// CUDA Kernel: 信号同步（设置信号 + 等待 CPU 完成）
// ============================================================================

__device__ __forceinline__ void gpu_memory_fence() {
    __threadfence_system();
}

/**
 * 单个 kernel 完成：设置信号 → 等待 CPU → 重置信号
 *
 * 执行流程：
 * 1. 设置 signal = GPU_DATA_READY (通知 CPU 数据已就绪)
 * 2. 轮询等待 signal == CPU_DONE
 * 3. 设置 signal = IDLE (准备下一轮)
 */
__global__ void signal_and_wait_kernel(SyncSlot* slot, void* user_data) {
    if (threadIdx.x != 0) return;

    // 设置用户数据指针
    slot->user_data = user_data;

    // 内存屏障，确保之前的 cudaMemcpyAsync D2H 完成
    gpu_memory_fence();

    // 通知 CPU: 数据准备好了
    slot->signal = SIGNAL_GPU_DATA_READY;
    gpu_memory_fence();

    // 等待 CPU 完成
    while (true) {
        gpu_memory_fence();
        if (slot->signal == SIGNAL_CPU_DONE) {
            break;
        }
    }

    // 重置为 IDLE
    gpu_memory_fence();
    slot->signal = SIGNAL_IDLE;
}

// ============================================================================
// Host API
// ============================================================================

/**
 * 初始化同步槽（分配 pinned memory）
 */
inline cudaError_t create_sync_slot(SyncSlot** slot) {
    cudaError_t err = cudaHostAlloc(slot, sizeof(SyncSlot),
                                     cudaHostAllocMapped | cudaHostAllocWriteCombined);
    if (err == cudaSuccess) {
        (*slot)->signal = SIGNAL_IDLE;
        (*slot)->user_data = nullptr;
    }
    return err;
}

/**
 * 销毁同步槽
 */
inline cudaError_t destroy_sync_slot(SyncSlot* slot) {
    return cudaFreeHost(slot);
}

/**
 * 提交任务并等待（优化版）
 *
 * @param stream      CUDA stream
 * @param slot        同步槽（pinned memory）
 * @param user_data   传给 CPU worker 的用户数据
 * @param d_input     Device 输入数据
 * @param h_input     Host 输入缓冲区（pinned memory）
 * @param input_size  输入大小
 * @param d_output    Device 输出缓冲区
 * @param h_output    Host 输出缓冲区（pinned memory）
 * @param output_size 输出大小
 */
inline void submit_and_wait(
    cudaStream_t stream,
    SyncSlot* slot,
    void* user_data,
    void* d_input,
    void* h_input,
    size_t input_size,
    void* d_output,
    void* h_output,
    size_t output_size)
{
    // 1. DMA: Device → Host (Copy Engine，不占用 SM)
    if (input_size > 0) {
        cudaMemcpyAsync(h_input, d_input, input_size, cudaMemcpyDeviceToHost, stream);
    }

    // 2. Kernel: 设置信号 + 等待 CPU 完成
    signal_and_wait_kernel<<<1, 1, 0, stream>>>(slot, user_data);

    // 3. DMA: Host → Device (Copy Engine，不占用 SM)
    if (output_size > 0) {
        cudaMemcpyAsync(d_output, h_output, output_size, cudaMemcpyHostToDevice, stream);
    }
}

/**
 * 仅信号同步（无数据传输）
 */
inline void signal_and_wait_only(
    cudaStream_t stream,
    SyncSlot* slot,
    void* user_data)
{
    signal_and_wait_kernel<<<1, 1, 0, stream>>>(slot, user_data);
}

} // namespace polling_sync_v2

#endif // POLLING_SYNC_V2_CUH
