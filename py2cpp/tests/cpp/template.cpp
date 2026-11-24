// Hand-written C++ version of py2cpp/target_template.py (running mean): stands in for Claude's reply
// when a project folder is converted in the tests.
#include <iostream>
#include <string>

#include "npy.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 2;
    }
    const std::string in = argv[1], out = argv[2];
    try {
        const auto x = npy::load<double>(in + "/in_x.npy");
        if (x.ndim() != 1 || x.size() == 0) {
            std::cerr << "error: x must be a non-empty 1-d array\n";
            return 1;
        }
        npy::Array<double> mean{x.shape, std::vector<double>(x.size())};
        double sum = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            sum += x.data[i];
            mean[i] = sum / static_cast<double>(i + 1);
        }
        npy::save(out + "/out_0.npy", mean);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
