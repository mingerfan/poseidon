#pragma once

namespace poseidon::cpu_hybrid
{
// Opt in on the calling thread only. Zero restores the original serial path.
// Nested parallel regions divide the budget before starting independent jobs.
class WorkerScope
{
public:
    explicit WorkerScope(unsigned workers);
    ~WorkerScope();
    WorkerScope(const WorkerScope &) = delete;
    WorkerScope &operator=(const WorkerScope &) = delete;
    static unsigned current() noexcept;

private:
    unsigned previous_;
};
} // namespace poseidon::cpu_hybrid
