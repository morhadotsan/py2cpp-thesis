// Hand-written C++ version of examples/own_numpy/target.py. It tests the recorded
// cases, npy.hpp, the program interface and the comparison before Claude is used.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

#include "npy.hpp"

static npy::Array<double> softmax(const npy::Array<double>& x) {
    const double m = *std::max_element(x.data.begin(), x.data.end());
    npy::Array<double> e{x.shape, std::vector<double>(x.size())};
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) sum += e[i] = std::exp(x[i] - m);
    for (auto& v : e.data) v /= sum;
    return e;
}

// np.convolve(x, ones(window) / window, mode="valid")
static npy::Array<double> moving_average(const npy::Array<double>& x, std::int64_t window) {
    const std::size_t w = static_cast<std::size_t>(window), n = x.size() - w + 1;
    const double weight = 1.0 / static_cast<double>(window);
    npy::Array<double> out{{n}, std::vector<double>(n)};
    for (std::size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (std::size_t k = 0; k < w; ++k) s += x[i + k] * weight;
        out[i] = s;
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: own_numpy <in_dir> <out_dir>\n";
        return 2;
    }
    const std::string in = argv[1], out = argv[2];
    try {
        const auto x = npy::load<double>(in + "/in_x.npy");
        const auto window = npy::load<std::int64_t>(in + "/in_window.npy");
        npy::save(out + "/out_0.npy", softmax(x));
        npy::save(out + "/out_1.npy", moving_average(x, window[0]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
