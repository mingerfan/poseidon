#pragma once

#include "poseidon/gpu/gpu_ciphertext.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>
#include <vector>

namespace poseidon::benchmark::s2c_first {

// Two-device ciphertext transfer supporting:
// 1) Direct P2P DMA (cudaMemcpyPeerAsync) when peer access is available (e.g., 2x4090 PXB),
// 2) Chunked dual-engine pinned host-staged DMA when P2P is unavailable (e.g., 2xA800 SYS),
// 3) Single-thread stream fork/join (fork_to_peer / record_return_from_peer / wait_return_on_primary)
//    so 2-GPU schedules are 100% capturable inside a single multi-GPU CUDA Graph.
class PeerCipherTransfer {
    using CT = gpu::GpuCiphertextData;
    using Word = gpu::GpuWord;
    std::array<Word *, 2> staging_{nullptr, nullptr};
    std::size_t capacity_words, chunk_words;
    bool p2p_enabled_ = false;
    std::array<std::vector<cudaEvent_t>, 2> ready;
    std::array<cudaStream_t, 2> dma{};
    std::array<cudaEvent_t, 2> produced{}, complete{};

    static bool query_p2p_requested() {
        const char *raw = std::getenv("POSEIDON_S2C_PEER_P2P");
        if (!raw || !*raw) return true;
        const std::string v(raw);
        if (v != "0" && v != "1")
            throw std::invalid_argument("POSEIDON_S2C_PEER_P2P must be 0 or 1");
        return v == "1";
    }

public:
    explicit PeerCipherTransfer(std::size_t max_q, std::size_t chunk_bytes = 4ULL << 20)
        : capacity_words(2 * 65536 * max_q), chunk_words(chunk_bytes / sizeof(Word)) {
        if (!max_q || max_q > 64 || chunk_bytes % sizeof(Word))
            throw std::invalid_argument("invalid peer staging capacity or chunk");
        if (chunk_words && query_p2p_requested()) {
            int can01 = 0, can10 = 0;
            gpu::gpu_check_cuda(cudaDeviceCanAccessPeer(&can01, 0, 1), "can access peer 0->1");
            gpu::gpu_check_cuda(cudaDeviceCanAccessPeer(&can10, 1, 0), "can access peer 1->0");
            if (can01 && can10) {
                gpu::gpu_check_cuda(cudaSetDevice(0), "p2p enable dev 0");
                cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled)
                    gpu::gpu_check_cuda(e0, "enable peer access 0->1");
                cudaGetLastError();
                gpu::gpu_check_cuda(cudaSetDevice(1), "p2p enable dev 1");
                cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled)
                    gpu::gpu_check_cuda(e1, "enable peer access 1->0");
                cudaGetLastError();
                p2p_enabled_ = true;
            }
        }
        gpu::gpu_check_cuda(cudaSetDevice(0), "peer staging device");
        for (int dir = 0; dir < 2; ++dir) {
            gpu::gpu_check_cuda(cudaMallocHost(reinterpret_cast<void **>(&staging_[dir]),
                capacity_words * sizeof(Word)), "peer pinned staging");
        }
        for (int device = 0; device < 2; ++device) {
            gpu::gpu_check_cuda(cudaSetDevice(device), "peer event device");
            gpu::gpu_check_cuda(cudaStreamCreateWithFlags(&dma[device], cudaStreamNonBlocking), "peer DMA stream");
            gpu::gpu_check_cuda(cudaEventCreateWithFlags(&produced[device], cudaEventDisableTiming), "peer producer event");
            gpu::gpu_check_cuda(cudaEventCreateWithFlags(&complete[device], cudaEventDisableTiming), "peer completion event");
            if (!chunk_words) continue;
            ready[device].resize(2 * ((capacity_words / 2 + chunk_words - 1) / chunk_words));
            for (auto &event : ready[device])
                gpu::gpu_check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "peer chunk event");
        }
        gpu::gpu_check_cuda(cudaSetDevice(0), "peer transfer restore primary");
    }

    ~PeerCipherTransfer() {
        for (int device = 0; device < 2; ++device) {
            cudaSetDevice(device);
            cudaStreamSynchronize(dma[device]);
            cudaStreamDestroy(dma[device]);
            cudaEventDestroy(produced[device]);
            cudaEventDestroy(complete[device]);
            for (auto event : ready[device]) cudaEventDestroy(event);
        }
        for (int dir = 0; dir < 2; ++dir) {
            if (staging_[dir]) cudaFreeHost(staging_[dir]);
        }
        cudaSetDevice(0);
    }

    PeerCipherTransfer(const PeerCipherTransfer &) = delete;
    PeerCipherTransfer &operator=(const PeerCipherTransfer &) = delete;

    bool p2p_enabled() const noexcept { return p2p_enabled_; }
    const char *route_name() const noexcept { return p2p_enabled_ ? "p2p_direct" : "host_staged"; }

    CT copy_async(const CT &source, int destination) {
        if (!chunk_words) throw std::logic_error("asynchronous peer copy needs chunks");
        return copy_impl(source, destination, true);
    }
    void wait_on_destination(int destination) {
        gpu::gpu_check_cuda(cudaSetDevice(destination), "peer consumer device");
        gpu::gpu_check_cuda(cudaStreamWaitEvent(gpu::gpu_execution_stream(), complete.at(destination), 0), "peer consumer dependency");
    }
    void synchronize(int destination) {
        gpu::gpu_check_cuda(cudaSetDevice(destination), "peer completion device");
        gpu::gpu_check_cuda(cudaEventSynchronize(complete.at(destination)), "peer DMA completion");
        gpu::gpu_check_cuda(cudaSetDevice(0), "peer completion restore primary");
    }
    CT copy(const CT &source, int destination) { return copy_impl(source, destination, false); }

    // Graph-capturable stream fork from device 0 (primary_stream) onto device 1 (peer_stream).
    CT fork_to_peer(const CT &source, cudaStream_t primary_stream, cudaStream_t peer_stream) {
        using gpu::gpu_check_cuda;
        struct Restore { ~Restore() { cudaSetDevice(0); } } restore;
        const auto words = validate_source(source, 0);
        const auto view = source.make_const_view();
        const Word *src0 = view.polys[0].shards[0].ptr;
        const Word *src1 = view.polys[1].shards[0].ptr;
        const bool contiguous_src = (src1 == src0 + words);

        gpu_check_cuda(cudaSetDevice(0), "fork producer device");
        gpu_check_cuda(cudaEventRecord(produced[0], primary_stream), "fork producer event");

        gpu_check_cuda(cudaSetDevice(1), "fork peer device");
        gpu_check_cuda(cudaStreamWaitEvent(peer_stream, produced[0], 0), "fork peer wait");

        CT result;
        {
            gpu::ScopedGpuExecutionStream scoped_peer(peer_stream);
            result = CT::allocate_single_device(source.meta.degree, source.meta.q_count, 2, 1);
        }
        result.meta = source.meta;
        Word *dst = result.fields_[0].data();

        if (p2p_enabled_) {
            gpu_check_cuda(cudaSetDevice(1), "fork p2p device");
            if (contiguous_src) {
                gpu_check_cuda(cudaMemcpyAsync(dst, src0, 2 * words * sizeof(Word),
                    cudaMemcpyDeviceToDevice, peer_stream), "fork p2p 2c");
            } else {
                gpu_check_cuda(cudaMemcpyAsync(dst, src0, words * sizeof(Word),
                    cudaMemcpyDeviceToDevice, peer_stream), "fork p2p c0");
                gpu_check_cuda(cudaMemcpyAsync(dst + words, src1, words * sizeof(Word),
                    cudaMemcpyDeviceToDevice, peer_stream), "fork p2p c1");
            }
        } else {
            gpu_check_cuda(cudaSetDevice(0), "fork dma0 device");
            gpu_check_cuda(cudaStreamWaitEvent(dma[0], produced[0], 0), "fork dma0 wait");
            Word *stage = staging_[0];
            std::size_t event_index = 0;
            const auto step = chunk_words ? chunk_words : words;
            for (std::size_t c = 0; c < 2; ++c) {
                const Word *src_c = view.polys[c].shards[0].ptr;
                for (std::size_t offset = 0; offset < words; offset += step) {
                    const auto count = std::min(step, words - offset);
                    gpu_check_cuda(cudaSetDevice(0), "fork D2H device");
                    gpu_check_cuda(cudaMemcpyAsync(stage + c * words + offset, src_c + offset,
                        count * sizeof(Word), cudaMemcpyDeviceToHost, dma[0]), "fork D2H");
                    const auto ev = ready[0].at(event_index++);
                    gpu_check_cuda(cudaEventRecord(ev, dma[0]), "fork D2H event");
                    gpu_check_cuda(cudaSetDevice(1), "fork H2D device");
                    gpu_check_cuda(cudaStreamWaitEvent(peer_stream, ev, 0), "fork H2D wait");
                    gpu_check_cuda(cudaMemcpyAsync(dst + c * words + offset, stage + c * words + offset,
                        count * sizeof(Word), cudaMemcpyHostToDevice, peer_stream), "fork H2D");
                }
            }
        }
        return result;
    }

    // Enqueue return transfer from device 1 (peer_stream) into preallocated primary_dst on device 0.
    // Call wait_return_on_primary(primary_stream) after enqueueing primary GPU parallel work to join.
    void record_return_from_peer(const CT &peer_result, CT &primary_dst, cudaStream_t peer_stream) {
        using gpu::gpu_check_cuda;
        struct Restore { ~Restore() { cudaSetDevice(0); } } restore;
        const auto words = validate_source(peer_result, 1);
        if (primary_dst.meta.degree != 65536 || primary_dst.meta.q_count != peer_result.meta.q_count ||
            primary_dst.fields_.empty() || primary_dst.fields_[0].device_id != 0)
            throw std::invalid_argument("preallocated primary destination mismatch");
        primary_dst.meta = peer_result.meta;

        const auto view = peer_result.make_const_view();
        const Word *src0 = view.polys[0].shards[0].ptr;
        const Word *src1 = view.polys[1].shards[0].ptr;
        const bool contiguous_src = (src1 == src0 + words);
        Word *dst = primary_dst.fields_[0].data();

        if (p2p_enabled_) {
            gpu_check_cuda(cudaSetDevice(1), "join p2p device");
            if (contiguous_src) {
                gpu_check_cuda(cudaMemcpyAsync(dst, src0, 2 * words * sizeof(Word),
                    cudaMemcpyDeviceToDevice, peer_stream), "join p2p 2c");
            } else {
                gpu_check_cuda(cudaMemcpyAsync(dst, src0, words * sizeof(Word),
                    cudaMemcpyDeviceToDevice, peer_stream), "join p2p c0");
                gpu_check_cuda(cudaMemcpyAsync(dst + words, src1, words * sizeof(Word),
                    cudaMemcpyDeviceToDevice, peer_stream), "join p2p c1");
            }
            gpu_check_cuda(cudaEventRecord(complete[1], peer_stream), "join p2p event");
        } else {
            Word *stage = staging_[1];
            std::size_t event_index = 0;
            const auto step = chunk_words ? chunk_words : words;
            for (std::size_t c = 0; c < 2; ++c) {
                const Word *src_c = view.polys[c].shards[0].ptr;
                for (std::size_t offset = 0; offset < words; offset += step) {
                    const auto count = std::min(step, words - offset);
                    gpu_check_cuda(cudaSetDevice(1), "join D2H device");
                    gpu_check_cuda(cudaMemcpyAsync(stage + c * words + offset, src_c + offset,
                        count * sizeof(Word), cudaMemcpyDeviceToHost, peer_stream), "join D2H");
                    const auto ev = ready[1].at(event_index++);
                    gpu_check_cuda(cudaEventRecord(ev, peer_stream), "join D2H event");
                    gpu_check_cuda(cudaSetDevice(0), "join H2D device");
                    gpu_check_cuda(cudaStreamWaitEvent(dma[0], ev, 0), "join H2D wait");
                    gpu_check_cuda(cudaMemcpyAsync(dst + c * words + offset, stage + c * words + offset,
                        count * sizeof(Word), cudaMemcpyHostToDevice, dma[0]), "join H2D");
                }
            }
            gpu_check_cuda(cudaSetDevice(0), "join dma0 complete device");
            gpu_check_cuda(cudaEventRecord(complete[0], dma[0]), "join dma0 complete");
        }
    }

    void wait_return_on_primary(cudaStream_t primary_stream) {
        gpu::gpu_check_cuda(cudaSetDevice(0), "join primary device");
        gpu::gpu_check_cuda(cudaStreamWaitEvent(
            primary_stream, p2p_enabled_ ? complete[1] : complete[0], 0), "join primary wait");
    }

private:
    std::size_t validate_source(const CT &source, int expected_from) const {
        const auto words = source.meta.degree * source.meta.q_count;
        if (source.meta.degree != 65536 || source.meta.p_count ||
            source.meta.component_count != 2 || !words || 2 * words > capacity_words)
            throw std::invalid_argument("unsupported peer ciphertext size/state");
        const auto view = source.make_const_view();
        if (view.polys.size() != 2 || view.polys[0].shards.empty())
            throw std::invalid_argument("unsupported peer component layout");
        for (const auto &poly : view.polys) {
            const auto &shards = poly.shards;
            if (shards.size() != 1 || shards[0].limb_begin || shards[0].coeff_begin ||
                shards[0].limb_count != source.meta.q_count ||
                shards[0].coeff_count != source.meta.degree ||
                shards[0].device_id != expected_from)
                throw std::invalid_argument("peer copy requires contiguous active-Q components");
        }
        return words;
    }

    CT copy_impl(const CT &source, int destination, bool asynchronous) {
        using gpu::gpu_check_cuda;
        using gpu::gpu_execution_stream;
        struct Restore { ~Restore() { cudaSetDevice(0); } } restore;
        if (destination < 0 || destination > 1)
            throw std::invalid_argument("invalid destination device");
        const int from = 1 - destination;
        const auto words = validate_source(source, from);
        const auto view = source.make_const_view();
        auto result = CT::allocate_single_device(source.meta.degree, source.meta.q_count, 2, destination);
        result.meta = source.meta;
        Word *stage = staging_[from];
        if (asynchronous) {
            gpu_check_cuda(cudaSetDevice(from), "peer producer device");
            gpu_check_cuda(cudaEventRecord(produced[from], gpu_execution_stream()), "peer producer ready");
            gpu_check_cuda(cudaSetDevice(destination), "peer allocation device");
            gpu_check_cuda(cudaEventRecord(produced[destination], gpu_execution_stream()), "peer allocation ready");
            if (p2p_enabled_) {
                gpu_check_cuda(cudaStreamWaitEvent(dma[destination], produced[from], 0), "p2p prod dep");
                gpu_check_cuda(cudaStreamWaitEvent(dma[destination], produced[destination], 0), "p2p alloc dep");
                for (std::size_t c = 0; c < 2; ++c) {
                    gpu_check_cuda(cudaMemcpyPeerAsync(result.fields_[0].data() + c * words, destination,
                        view.polys[c].shards[0].ptr, from, words * sizeof(Word), dma[destination]), "peer p2p async");
                }
                gpu_check_cuda(cudaEventRecord(complete[destination], dma[destination]), "peer p2p complete");
                return result;
            }
            gpu_check_cuda(cudaSetDevice(from), "peer dma prod dev");
            gpu_check_cuda(cudaStreamWaitEvent(dma[from], produced[from], 0), "peer DMA producer dependency");
            gpu_check_cuda(cudaSetDevice(destination), "peer dma alloc dev");
            gpu_check_cuda(cudaStreamWaitEvent(dma[destination], produced[destination], 0), "peer DMA allocation dependency");
        }
        std::size_t event_index = 0;
        for (std::size_t c = 0; c < 2; ++c) {
            const auto step = chunk_words ? chunk_words : words;
            for (std::size_t offset = 0; offset < words; offset += step) {
                const auto count = std::min(step, words - offset);
                gpu_check_cuda(cudaSetDevice(from), "peer D2H device");
                gpu_check_cuda(cudaMemcpyAsync(stage + c * words + offset,
                    view.polys[c].shards[0].ptr + offset, count * sizeof(Word),
                    cudaMemcpyDeviceToHost, asynchronous ? dma[from] : gpu_execution_stream()), "peer D2H");
                if (chunk_words) {
                    const auto event = ready[from].at(event_index++);
                    gpu_check_cuda(cudaEventRecord(event, asynchronous ? dma[from] : gpu_execution_stream()), "peer D2H event");
                    gpu_check_cuda(cudaSetDevice(destination), "peer H2D device");
                    gpu_check_cuda(cudaStreamWaitEvent(asynchronous ? dma[destination] : gpu_execution_stream(), event, 0), "peer H2D dependency");
                    gpu_check_cuda(cudaMemcpyAsync(result.fields_[0].data() + c * words + offset,
                        stage + c * words + offset, count * sizeof(Word), cudaMemcpyHostToDevice,
                        asynchronous ? dma[destination] : gpu_execution_stream()), "peer H2D chunk");
                }
            }
        }
        if (!chunk_words) {
            gpu_check_cuda(cudaStreamSynchronize(gpu_execution_stream()), "peer serial D2H ready");
            result.fields_[0].buffer.copy_from_host(stage, 2 * words);
        } else {
            gpu_check_cuda(cudaSetDevice(destination), "peer completion device");
            if (asynchronous) gpu_check_cuda(cudaEventRecord(complete[destination], dma[destination]), "peer asynchronous completion");
            else gpu_check_cuda(cudaStreamSynchronize(gpu_execution_stream()), "peer chunks ready");
        }
        return result;
    }
};

} // namespace poseidon::benchmark::s2c_first
