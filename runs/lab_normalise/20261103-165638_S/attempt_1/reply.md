```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// The source of labnorm.normalise was not provided. This program assumes it
// standardises each column: (X - X.mean(axis=0)) / X.std(axis=0), with ddof=0.
// No special handling is applied for zero-variance columns.

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }

    std::string in_dir = argv[1], out_dir = argv[2];

    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) {
            std::cerr << "X must be 2-d\n";
            return 1;
        }

        std::size_t n = X.shape[0], m = X.shape[1];
        std::vector<double> mean(m, 0.0), sd(m, 0.0);

        // Column means.
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < m; ++j)
                mean[j] += X.data[i * m + j];
        for (std::size_t j = 0; j < m; ++j)
            mean[j] /= (double)n;

        // Population standard deviation (ddof = 0).
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < m; ++j) {
                double d = X.data[i * m + j] - mean[j];
                sd[j] += d * d;
            }
        for (std::size_t j = 0; j < m; ++j)
            sd[j] = std::sqrt(sd[j] / (double)n);

        // Standardise each element.
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < m; ++j)
                out.data[i * m + j] = (X.data[i * m + j] - mean[j]) / sd[j];

        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```