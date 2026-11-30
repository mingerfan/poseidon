#define POSEIDON_S2C_FIRST_RESNET20_LIBRARY
#define POSEIDON_S2C_FIRST_ENABLE_TIMING
#include "src/bootstrap_network_precision.cpp"
#include "src/default_optimizations.h"

int main(int argc, char **argv)
{
    const bool metadata = argc > 1 && std::string(argv[1]) == "--metadata-only";
    if (argc > (metadata ? 3 : 2) || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::cout << "Usage: poseidon_resnet20_manual [--metadata-only] [image_id]\n";
        return argc == 2 ? 0 : 2;
    }
    if (setenv("POSEIDON_S2C_CUPTI", "0", 0) ||
        setenv("POSEIDON_S2C_EXTRA_WARMUPS", "2", 0) ||
        setenv("POSEIDON_S2C_ITERATIONS", "11", 0))
        throw std::runtime_error("cannot set the manual ResNet-20 timing defaults");

    poseidon::benchmark::s2c_first::apply_default_optimizations();
    poseidon::gpu::reload_opt_flags();
    std::string mode = metadata ? "--metadata-only" : "--bounded-inference";
    std::string fixture = RESNET20_MANUAL_FIXTURE;
    std::string image = argc > 1 + metadata ? argv[1 + metadata] : "0";
    char *args[] = {argv[0], mode.data(), fixture.data(), image.data()};
    return run_s2c_first_resnet20_application(4, args);
}
