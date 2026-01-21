# Polling-Based CPU-GPU Synchronization Design

## 概述

本实现提供基于内存轮询的 CPU-GPU 同步机制，适用于**需要数据传输**的场景。

### 设计目标
- 使用 pinned memory 实现 CPU-GPU 直接内存共享
- 数据传输使用 cudaMemcpyAsync (DMA)，不占用 SM
- Kernel 只负责信号同步，最小化 GPU 占用

### 适用场景
- **推荐使用**: CPU-GPU 间有数据传输的任务（如 expert offloading）
- **不推荐**: 仅需信号同步、无数据传输的场景（cudaLaunchHostFunc 更快）

## 性能对比

| 场景 | cudaLaunchHostFunc | Polling | 差异 |
|------|-------------------|---------|------|
| 仅信号同步 | 6.44 us | 12.64 us | CUDA 快 ~2x |
| 带 64B 数据拷贝 | 22.18 us | 16.07 us | **Polling 快 ~28%** |

### 结论
- **仅信号同步**: cudaLaunchHostFunc 更优（NVIDIA 高度优化的中断机制）
- **带数据传输**: Polling 更优（避免了 cudaLaunchHostFunc 后"通知 GPU 继续"的开销）

## 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                         Pinned Memory                            │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  SyncSlot                                                │    │
│  │  ├── signal (volatile int32_t) ◄─── CPU/GPU 都可读写     │    │
│  │  └── user_data (void*)         ◄─── 传给 CPU 的参数      │    │
│  ├─────────────────────────────────────────────────────────┤    │
│  │  h_input[]   ◄─── cudaMemcpyAsync D2H, CPU 读           │    │
│  │  h_output[]  ◄─── CPU 写, cudaMemcpyAsync H2D           │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
         ▲                                        ▲
         │ DMA                                    │ Poll
    ┌────┴────┐                              ┌────┴────┐
    │   GPU   │                              │   CPU   │
    │ Stream  │                              │ Polling │
    │         │                              │ Thread  │
    └─────────┘                              └─────────┘
```

## 同步协议

### 信号状态
```c
enum SignalState {
  SIGNAL_IDLE = 0,           // 空闲状态，slot 可用
  SIGNAL_GPU_DATA_READY = 1, // GPU 已写入数据，等待 CPU 处理
  SIGNAL_CPU_DONE = 2,       // CPU 处理完成，GPU 可继续
};
```

### 完整同步流程

```
时间轴:
────────────────────────────────────────────────────────────────────►

GPU Stream (submit_and_wait):
  │
  ├─► 1. cudaMemcpyAsync D2H (Copy Engine, 不占用 SM)
  │
  ├─► 2. signal_and_wait_kernel <<<1,1>>>
  │       │
  │       ├─► 2a. slot->user_data = user_data
  │       │
  │       ├─► 2b. __threadfence_system()
  │       │
  │       ├─► 2c. signal = GPU_DATA_READY  ────────────────────────┐
  │       │                                                        │
  │       ├─► 2d. 轮询等待 signal == CPU_DONE  ◄───────────────────┼──┐
  │       │                                                        │  │
  │       └─► 2e. signal = IDLE                                   │  │
  │                                                                │  │
  ├─► 3. cudaMemcpyAsync H2D (Copy Engine, 不占用 SM)             │  │
  │                                                                │  │
  └─► 4. 继续后续 GPU 操作                                         │  │
                                                                   │  │
CPU Polling Thread:                                                │  │
  │                                                                │  │
  ├─► 持续轮询 slot->signal                                        │  │
  │       │                                                        │  │
  │       ├─► 检测到 signal == GPU_DATA_READY  ◄───────────────────┘  │
  │       │                                                           │
  │       ├─► 读取 h_input, 执行 CPU 计算, 写入 h_output             │
  │       │                                                           │
  │       ├─► memory_fence()                                         │
  │       │                                                           │
  │       └─► signal = CPU_DONE  ─────────────────────────────────────┘
  │
  └─► 继续轮询
```

## 文件结构

```
polling_sync/
├── polling_sync.cuh        # Header-only 实现（kernel + host API）
├── polling_sync_test.cu    # 测试和延迟对比
└── POLLING_SYNC_DESIGN.md  # 本文档
```

## 关键数据结构

### SyncSlot
同步槽（必须在 pinned memory 中）：
```cpp
struct alignas(64) SyncSlot {
  volatile int32_t signal;  // 信号标志
  void* user_data;          // 传给 CPU 的用户数据
  char _padding[...];       // 填充到 64 字节
};
```

## API 使用示例

### 初始化
```cpp
#include "polling_sync.cuh"

using namespace polling_sync;

// 创建同步槽
SyncSlot* slot;
create_sync_slot(&slot);

// 分配 pinned memory 缓冲区
float* h_input;
float* h_output;
cudaHostAlloc(&h_input, DATA_SIZE, cudaHostAllocDefault);
cudaHostAlloc(&h_output, DATA_SIZE, cudaHostAllocDefault);

// 分配 device memory
float* d_input;
float* d_output;
cudaMalloc(&d_input, DATA_SIZE);
cudaMalloc(&d_output, DATA_SIZE);
```

### CPU 轮询线程
```cpp
// 在单独的线程中轮询 slot->signal
while (!should_stop) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (slot->signal == SIGNAL_GPU_DATA_READY) {
        // 执行 CPU 计算
        process(h_input, h_output, slot->user_data);

        std::atomic_thread_fence(std::memory_order_seq_cst);
        slot->signal = SIGNAL_CPU_DONE;
    }
}
```

### GPU 端提交任务
```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);

// 提交并等待（包含数据传输）
submit_and_wait(stream, slot, user_data,
                d_input, h_input, input_size,
                d_output, h_output, output_size);

cudaStreamSynchronize(stream);

// 或者仅信号同步（无数据传输）
signal_and_wait_only(stream, slot, user_data);
```

### 清理
```cpp
destroy_sync_slot(slot);
cudaFreeHost(h_input);
cudaFreeHost(h_output);
cudaFree(d_input);
cudaFree(d_output);
```

## 性能优化

### 1. 内存对齐
SyncSlot 按 cache line (64 bytes) 对齐，避免 false sharing。

### 2. DMA 数据传输
使用 cudaMemcpyAsync 通过 Copy Engine 传输数据，不占用 SM。

### 3. 单 Kernel 同步
合并 signal 和 wait 到单个 kernel，减少 kernel 启动开销。

### 4. Busy Wait
CPU 轮询线程使用 busy wait 模式，实现最低延迟。

## 内存一致性

### GPU 端
使用 `__threadfence_system()` 确保写入对 CPU 可见：
```cuda
// 写入数据
host_buffer[i] = data;
// 内存屏障
__threadfence_system();
// 写入信号
slot->signal = GPU_DATA_READY;
__threadfence_system();
```

### CPU 端
使用 `std::atomic_thread_fence(std::memory_order_seq_cst)` 确保内存顺序：
```cpp
// 内存屏障
std::atomic_thread_fence(std::memory_order_seq_cst);
// 读取信号
int32_t sig = slot->signal;
```

## 与现有代码的集成

### 替换 cudaLaunchHostFunc + cudaMemcpyAsync
原代码:
```cpp
cudaMemcpyAsync(h_input, d_input, size, cudaMemcpyDeviceToHost, stream);
cudaLaunchHostFunc(stream, host_func, args);
cudaMemcpyAsync(d_output, h_output, size, cudaMemcpyHostToDevice, stream);
```

新代码:
```cpp
submit_and_wait(stream, slot, user_data,
                d_input, h_input, input_size,
                d_output, h_output, output_size);
```

## 注意事项

1. **Pinned Memory 开销**: 首次分配 pinned memory 较慢，应在初始化时完成
2. **GPU 占用**: 轮询 kernel 会占用 GPU 资源，适合延迟敏感场景
3. **CPU 占用**: Busy wait 模式会占满一个 CPU 核心
4. **错误处理**: 需要处理 CUDA 错误和超时情况

## TODO

1. [ ] 添加超时机制
2. [ ] 支持多 GPU
3. [ ] 添加性能计数器
4. [ ] 集成到现有的 CPUInfer 类中
