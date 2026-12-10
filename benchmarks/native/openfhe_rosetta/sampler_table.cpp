#include "binfhecontext.h"

#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using Sampler = lbcrypto::DiscreteGaussianGeneratorImpl<lbcrypto::NativeVector>;

// Explicit instantiation may name private members. Read the constructed
// object's actual fields without changing OpenFHE headers or class layout.
template <class Tag, typename Tag::Member field>
struct ReadMember {
    friend typename Tag::Member member(Tag) { return field; }
};

struct ZeroMass {
    using Member = double Sampler::*;
    friend Member member(ZeroMass);
};
struct Thresholds {
    using Member = std::vector<double> Sampler::*;
    friend Member member(Thresholds);
};
template struct ReadMember<ZeroMass, &Sampler::m_a>;
template struct ReadMember<Thresholds, &Sampler::m_vals>;

void print_table(const char* label, const Sampler& sampler) {
    const auto& values = sampler.*member(Thresholds{});
    if (sampler.GetStd() != 3.19 || values.size() != 39)
        throw std::runtime_error("unexpected Gaussian table geometry");
    std::cout << label << ' ' << sampler.*member(ZeroMass{});
    for (double value : values)
        std::cout << ' ' << value;
    std::cout << '\n';
}
}  // namespace

int main() {
    lbcrypto::BinFHEContext context;
    // Out-of-line constructor in the installed OpenFHE archive. No key
    // generation, PRNG construction, or invocation of a sampling method.
    context.GenerateBinFHEContext(lbcrypto::STD128, false, 25, 0, lbcrypto::GINX, false);
    const auto params = context.GetParams();
    std::cout << std::hexfloat;
    print_table("lwe", params->GetLWEParams()->GetDgg());
    print_table("ksk", params->GetLWEParams()->GetDggKS());
    print_table("ring", params->GetRingGSWParams()->GetDgg());
}
