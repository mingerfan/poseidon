// Same parameter construction as tests/runtime/poseidon_gpu_scalar_test.cpp:100-102.
#include "poseidon/keygenerator.h"
#include "poseidon/parameters_literal.h"
#include "poseidon/poseidon_context.h"
#include <iostream>
#include <vector>
int main() {
    poseidon::ParametersLiteral literal(CKKS, 12, 11, 40, 0, 0, poseidon::Modulus(0), {}, {},
                                        poseidon::sec_level_type::none);
    literal.set_log_modulus(std::vector<std::uint32_t>(7, 30), std::vector<std::uint32_t>(2, 30));
    poseidon::PoseidonContext context(literal);
    try {
        poseidon::KeyGenerator generator(context);
        std::cout << "KeyGenerator constructed (hamming_weight=" << context.parameters_literal()->hamming_weight() << ")\n";
        return 0;
    } catch (const std::exception &e) {
        std::cout << "throws: " << e.what() << "\n";
        return 3;
    }
}
