#pragma once

#include "poseidon/gpu/gpu_ciphertext.h"
#include "poseidon/gpu/kernels/gpu_evalmod_pair_kernels.h"
#include <rmm/mr/device/pool_memory_resource.hpp>
#include <array>
#include <chrono>
#include <iostream>

namespace poseidon::benchmark::s2c_first {

// A graph's temporary pointers outlive the host objects created during capture.
// Keep their backing blocks in a private pool until the graph is destroyed.
// Supports both 1-GPU and 2-GPU stream-fork/join CUDA Graph capture by keeping
// an independent private pool per participating device.
class CudaGraphReplay {
    using Pool = rmm::mr::pool_memory_resource<rmm::mr::device_memory_resource>;
    struct Memory {
        int device_id = 0;
        std::shared_ptr<void> upstream_owner;
        Pool pool;
        explicit Memory(int dev = 0)
            : device_id(dev),
              upstream_owner([dev] {
                  gpu::gpu_check_cuda(cudaSetDevice(dev), "graph pool device");
                  return gpu::device_memory_resource_owner(
                      rmm::mr::get_current_device_resource());
              }()),
              pool(rmm::mr::get_current_device_resource(), 0) {
            gpu::gpu_check_cuda(cudaSetDevice(0), "graph pool restore primary");
        }
        ~Memory() {
            cudaSetDevice(device_id);
            gpu::unregister_device_memory_resource_owner(&pool, this);
            cudaSetDevice(0);
        }
    };
    std::array<std::shared_ptr<Memory>, 2> memories_{};
    cudaGraphExec_t executable_ = nullptr;
    gpu::GpuCiphertextData output_;

public:
    CudaGraphReplay() = default;
    CudaGraphReplay(const CudaGraphReplay &) = delete;
    CudaGraphReplay &operator=(const CudaGraphReplay &) = delete;
    ~CudaGraphReplay() { reset(); }

    void reset() {
        // The caller synchronizes before changing configuration or destruction.
        if (executable_) cudaGraphExecDestroy(executable_);
        executable_ = nullptr;
        output_ = gpu::GpuCiphertextData{};
    }
    bool ready() const { return executable_ != nullptr; }
    rmm::mr::device_memory_resource *resource(int dev = 0) {
        auto &mem = memories_.at(static_cast<std::size_t>(dev));
        if (!mem) {
            mem = std::make_shared<Memory>(dev);
            gpu::register_device_memory_resource_owner(&mem->pool, mem);
        }
        return &mem->pool;
    }

    template<class Execute> void prepare(Execute &&execute, int devices = 1) {
        reset();
        gpu::ScopedGpuMemoryResource arena0(resource(0), 0);
        gpu::ScopedGpuMemoryResource arena1(devices == 2 ? resource(1) : nullptr, 1);
        // Populate the pool(s) and settle stream ownership before capture. This
        // also executes lazy initialization outside the graph and online timer.
        {
            auto warm = execute();
            gpu::gpu_check_cuda(cudaStreamSynchronize(gpu::gpu_execution_stream()),
                                "graph private-pool warmup");
            if (devices == 2) {
                gpu::gpu_check_cuda(cudaSetDevice(1), "graph peer warmup sync device");
                gpu::gpu_check_cuda(cudaDeviceSynchronize(), "graph peer warmup sync");
                gpu::gpu_check_cuda(cudaSetDevice(0), "graph peer warmup restore");
            }
        }
        gpu::gpu_check_cuda(cudaStreamSynchronize(gpu::gpu_execution_stream()),
                            "graph private-pool release");
        if (devices == 2) {
            gpu::gpu_check_cuda(cudaSetDevice(1), "graph peer release sync device");
            gpu::gpu_check_cuda(cudaDeviceSynchronize(), "graph peer release sync");
            gpu::gpu_check_cuda(cudaSetDevice(0), "graph peer release restore");
        }
        const auto begin = std::chrono::steady_clock::now();
        cudaGraph_t graph = nullptr;
        gpu::gpu_check_cuda(cudaSetDevice(0), "inference graph capture device");
        gpu::gpu_check_cuda(cudaStreamBeginCapture(gpu::gpu_execution_stream(),
                            cudaStreamCaptureModeThreadLocal), "inference graph begin");
        try {
            output_ = execute();
            gpu::gpu_check_cuda(cudaSetDevice(0), "inference graph end device");
        } catch (...) {
            cudaSetDevice(0);
            cudaStreamEndCapture(gpu::gpu_execution_stream(), &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        gpu::gpu_check_cuda(cudaStreamEndCapture(gpu::gpu_execution_stream(), &graph),
                            "inference graph end");
        struct Cleanup { cudaGraph_t graph; ~Cleanup() { cudaGraphDestroy(graph); } } cleanup{graph};
        std::size_t nodes = 0;
        gpu::gpu_check_cuda(cudaGraphGetNodes(graph, nullptr, &nodes), "graph node count");
        std::vector<cudaGraphNode_t> graph_nodes(nodes);
        gpu::gpu_check_cuda(cudaGraphGetNodes(graph, graph_nodes.data(), &nodes), "graph nodes");
        std::size_t small_kernel_nodes = 0;
        for(auto node:graph_nodes) {
            cudaGraphNodeType type;
            gpu::gpu_check_cuda(cudaGraphNodeGetType(node,&type),"graph node type");
            if(type==cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams parameters{};
                gpu::gpu_check_cuda(cudaGraphKernelNodeGetParams(node,&parameters),"graph kernel parameters");
                small_kernel_nodes += gpu::kernel::is_componentwise_kernel(parameters.func);
            }
        }
        gpu::gpu_check_cuda(cudaGraphInstantiateWithFlags(&executable_, graph, 0), "inference graph instantiate");
        gpu::gpu_check_cuda(cudaGraphUpload(executable_, gpu::gpu_execution_stream()), "inference graph upload");
        gpu::gpu_check_cuda(cudaStreamSynchronize(gpu::gpu_execution_stream()), "inference graph upload wait");
        launch();
        gpu::gpu_check_cuda(cudaStreamSynchronize(gpu::gpu_execution_stream()), "inference graph warm replay");
        std::cout << "CUDA_GRAPH_PREPARED nodes=" << nodes
                  << " devices=" << devices
                  << " small_kernel_nodes=" << small_kernel_nodes
                  << " private_pool_MiB=" << double(memories_[0]->pool.pool_size()) / (1ULL << 20);
        if (devices == 2 && memories_[1]) {
            std::cout << " peer_private_pool_MiB=" << double(memories_[1]->pool.pool_size()) / (1ULL << 20);
        }
        std::cout << " capture_instantiate_ms=" << std::chrono::duration<double,std::milli>(
                       std::chrono::steady_clock::now()-begin).count()
                  << " setup_in_online=false\n";
    }

    const gpu::GpuCiphertextData &launch() {
        if (!ready()) throw std::logic_error("inference graph has not been prepared");
        gpu::gpu_check_cuda(cudaGraphLaunch(executable_, gpu::gpu_execution_stream()),
                            "inference graph replay");
        return output_;
    }
};
} // namespace poseidon::benchmark::s2c_first
