I couldn't see the source of `labnorm.normalise`, and no compiled-function description was provided, so this program is based on a guess. It assumes per-column z-score standardisation, `(X - X.mean(axis=0)) / X.std(axis=0)`, with population std (ddof=0, NumPy's default). If `normalise` instead scales each row to unit length, min-max scales, or uses a different std convention, the outputs will not match.

- **Summation order:** sums along axis 0 are accumulated row by row, the order NumPy uses for a C-ordered array, so float results should agree to about 1e-9.
- **Zero-variance columns:** these divide by zero and give NaN or inf, as plain NumPy would, rather than being replaced by 1.
- **Errors:** a non-2-d input, or a load or save failure, prints a message to stderr and exits with code 1.

```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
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
        size_t n = X.shape[0], m = X.shape[1];
        std::vector<double> mean(m, 0.0), var(m, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) mean[j] += X.data[i * m + j];
        for (size_t j = 0; j < m; ++j) mean[j] = mean[j] / (double)n;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double d = X.data[i * m + j] - mean[j];
                var[j] += d * d;
            }
        std::vector<double> sd(m);
        for (size_t j = 0; j < m; ++j) sd[j] = std::sqrt(var[j] / (double)n);
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                out.data[i * m + j] = (X.data[i * m + j] - mean[j]) / sd[j];
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```