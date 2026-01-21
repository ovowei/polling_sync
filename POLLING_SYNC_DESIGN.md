# Polling-Based CPU-GPU Synchronization Design

## 概述

本实现将原有的 `cudaLaunchHostFunc` / `cudaStreamSynchronize` 同步方式替换为基于内存轮询的低延迟同步机制。

### 原有方式的问题
- `cudaLaunchHostFunc` 有内核启动开销
- `cudaStreamSynchronize` 会阻塞 GPU 流
- 整体延迟较高，不适合频繁的小任务同步

### 新方式的优势
- 使用 pinned memory 实现 CPU-GPU 直接内存共享
- 轮询方式避免了内核启动和流同步的开销
- 可以实现更低的端到端延迟

## 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                         Pinned Memory                            │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  SyncSlot[0]                                             │    │
│  │  ├── signal (volatile int32_t) ◄─── CPU/GPU 都可读写     │    │
│  │  ├── TaskDescriptor (func_ptr, user_data, sizes)        │    │
│  │  ├── host_input_buffer  ◄─── GPU写, CPU读               │    │
│  │  └── host_output_buffer ◄─── CPU写, GPU读               │    │
│  ├─────────────────────────────────────────────────────────┤    │
│  │  SyncSlot[1] ... SyncSlot[N-1]                          │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
         ▲                                        ▲
         │                                        │
    ┌────┴────┐                              ┌────┴────┐
    │   GPU   │                              │   CPU   │
    │ Kernel  │                              │ Polling │
    │         │                              │ Thread  │
    └─────────┘                              └─────────┘
```

## 同步协议

### 信号状态
```c
enum SignalState {
  SIGNAL_IDLE = 0,           // 空闲状态，slot 可用
  SIGNAL_GPU_DATA_READY = 1, // GPU 已写入数据，等待 CPU 处理
  SIGNAL_CPU_DONE = 2,       // CPU 处理完成，等待 GPU 取回结果
  SIGNAL_SHUTDOWN = 3,       // 关闭信号
};
```

### 完整同步流程

```
时间轴:
────────────────────────────────────────────────────────────────────►

GPU Stream:
  │
  ├─► 1. 启动 submit_and_wait_kernel
  │       │
  │       ├─► 1a. memcpy: device_input → host_input_buffer
  │       │
  │       ├─► 1b. 设置 TaskDescriptor (func_ptr, user_data, sizes)
  │       │
  │       ├─► 1c. __threadfence_system()
  │       │
  │       ├─► 1d. signal = GPU_DATA_READY  ─────────────────────────┐
  │       │                                                         │
  │       ├─► 1e. 轮询等待 signal == CPU_DONE  ◄────────────────────┼──┐
  │       │                                                         │  │
  │       ├─► 1f. memcpy: host_output_buffer → device_output       │  │
  │       │                                                         │  │
  │       └─► 1g. signal = IDLE                                    │  │
  │                                                                 │  │
  └─► 2. 继续后续 GPU 操作                                          │  │
                                                                    │  │
CPU Polling Thread:                                                 │  │
  │                                                                 │  │
  ├─► 持续轮询所有 slot 的 signal                                   │  │
  │       │                                                         │  │
  │       ├─► 检测到 signal == GPU_DATA_READY  ◄────────────────────┘  │
  │       │                                                            │
  │       ├─► 读取 TaskDescriptor                                      │
  │       │                                                            │
  │       ├─► 调用 worker_func(slot_id, task, input, output)          │
  │       │       │                                                    │
  │       │       ├─► 解析参数                                         │
  │       │       ├─► 读取 host_input_buffer                          │
  │       │       ├─► 执行 CPU 计算                                    │
  │       │       └─► 写入 host_output_buffer                         │
  │       │                                                            │
  │       ├─► memory_fence()                                          │
  │       │                                                            │
  │       └─► signal = CPU_DONE  ──────────────────────────────────────┘
  │
  └─► 继续轮询
```

## 文件结构

```
cpu_backend/
├── polling_sync.h      # 头文件：数据结构和接口定义
├── polling_sync.cpp    # CPU 端实现：CPUPollingSyncManager
├── polling_sync.cu     # GPU 端实现：CUDA kernels
└── POLLING_SYNC_DESIGN.md  # 本文档
```

## 关键数据结构

### SyncSlot
每个 slot 代表一个独立的同步通道，支持流水线操作：
```cpp
struct alignas(64) SyncSlot {
  volatile int32_t signal;    // 信号标志
  int32_t slot_id;            // slot 编号
  TaskDescriptor task;        // 任务描述符
  void* host_input_buffer;    // 输入缓冲区指针
  void* host_output_buffer;   // 输出缓冲区指针
};
```

### TaskDescriptor
描述 CPU 需要执行的任务：
```cpp
struct alignas(64) TaskDescriptor {
  void* func_ptr;     // 函数指针
  void* user_data;    // 用户数据指针
  size_t input_size;  // 输入数据大小
  size_t output_size; // 输出数据大小
};
```

## API 使用示例

### 初始化
```cpp
#include "polling_sync.h"

using namespace polling_sync;

// 配置
PollingSyncConfig config;
config.num_slots = 4;              // 4 个并发 slot
config.input_buffer_size = 1 << 20;  // 1 MB 输入缓冲
config.output_buffer_size = 1 << 20; // 1 MB 输出缓冲
config.polling_interval_ns = 0;    // busy wait 模式

// 创建 CPU 端管理器
auto cpu_manager = std::make_unique<CPUPollingSyncManager>(
    config,
    [](int slot_id, TaskDescriptor* task, void* input, void* output) {
        // 在这里处理 CPU 任务
        auto func = reinterpret_cast<void(*)(void*, void*, void*)>(task->func_ptr);
        func(input, output, task->user_data);
    }
);

// 启动轮询线程
cpu_manager->start();

// 创建 GPU 端启动器
auto gpu_launcher = std::make_unique<GPUSyncKernelLauncher>(
    cpu_manager->get_device_slots(),
    cpu_manager->get_num_slots()
);
```

### GPU 端提交任务
```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);

// 同步方式：提交并等待
gpu_launcher->submit_and_wait(
    stream,
    0,                    // slot_id
    (void*)my_cpu_func,   // 函数指针
    user_data,            // 用户数据
    device_input,         // 设备端输入
    input_size,           // 输入大小
    device_output,        // 设备端输出
    output_size           // 输出大小
);

// 或者异步方式
gpu_launcher->submit_async(stream, 0, func, user_data, device_input, input_size);
// ... 可以做其他 GPU 工作 ...
gpu_launcher->wait_and_retrieve(stream, 0, device_output, output_size);
```

### 关闭
```cpp
cpu_manager->stop();
```

## 性能优化

### 1. 内存对齐
所有共享数据结构都按 cache line (64 bytes) 对齐，避免 false sharing。

### 2. 多线程数据拷贝
对于大数据块，使用多线程 kernel 并行拷贝：
```cpp
// 小数据 (<4KB): 单线程 kernel
// 大数据 (>=4KB): 256 线程 kernel
```

### 3. 流水线
多个 slot 支持流水线操作，GPU 可以在等待一个 slot 时处理其他任务。

### 4. Busy Wait vs Sleep
- `polling_interval_ns = 0`: Busy wait，最低延迟
- `polling_interval_ns > 0`: 定期休眠，降低 CPU 占用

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

### 替换 cudaLaunchHostFunc
原代码:
```cpp
cudaLaunchHostFunc(stream, (cudaHostFn_t)func, args);
```

新代码:
```cpp
gpu_launcher->submit_and_wait(stream, slot_id, func, args, input, in_size, output, out_size);
```

### 替换 sync_with_cuda_stream
原代码:
```cpp
void sync_with_cuda_stream(intptr_t stream, size_t allow_n_pending) {
    cudaLaunchHostFunc((cudaStream_t)stream, (cudaHostFn_t)&sync_, (void*)args);
}
```

新代码:
```cpp
// 使用轮询同步，不需要显式的 sync 调用
// 任务提交后自动同步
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
4. [ ] 优化大数据块的拷贝（使用 cudaMemcpyAsync）
5. [ ] 集成到现有的 CPUInfer 类中
