// Reads in_a (float64, 2-d), in_b (int64, 1-d), in_c (int32, 0-d), in_d (float64, 0-d)
// and in_e (float64, shape (0, 3)), and writes simple functions of them back.
#include <iostream>
#include <string>

#include "npy.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: roundtrip <in_dir> <out_dir>\n";
        return 2;
    }
    const std::string in = argv[1], out = argv[2];
    try {
        auto a = npy::load<double>(in + "/in_a.npy");
        auto b = npy::load<std::int64_t>(in + "/in_b.npy");
        auto c = npy::load<std::int32_t>(in + "/in_c.npy");
        auto d = npy::load<double>(in + "/in_d.npy");
        auto e = npy::load<double>(in + "/in_e.npy");
        for (auto& v : a.data) v *= 2.0;
        for (auto& v : b.data) v += 1;
        npy::save(out + "/out_0.npy", a);
        npy::save(out + "/out_1.npy", b);
        npy::save(out + "/out_2.npy", c);
        npy::save_scalar(out + "/out_3.npy", d[0] + 0.5);
        npy::save(out + "/out_4.npy", e);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
