The source of `labnorm.normalise` is not shown, and no compiled functions were listed, so I had to guess what it does. **This program assumes column-wise z-score standardisation:** `(X - X.mean(axis=0)) / X.std(axis=0)`, with the population standard deviation (`ddof=0`). If `normalise` actually does something else, such as min-max scaling or row-wise L2 normalisation, the output will be wrong.

Other choices that follow from that assumption:
- **Summation order:** column sums are accumulated row by row, matching how NumPy reduces along axis 0 of a C-ordered array.
- **Constant columns:** a column with zero spread is divided as-is and gives NaN or inf, as plain NumPy does. It is not replaced by 1 the way scikit-learn's `StandardScaler` would.
- **Errors:** an input that is not 2-d, or a failed load or save, prints a message to stderr, writes nothing and exits with code 1.

```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <limits>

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
        size_t n = X.shape[0], m = X.shape[1];
        std::vector<double> mean(m, 0.0), var(m, 0.0), sd(m, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                mean[j] += X.data[i * m + j];
        for (size_t j = 0; j < m; ++j) mean[j] = mean[j] / (double)n;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double d = X.data[i * m + j] - mean[j];
                var[j] += d * d;
            }
        for (size_t j = 0; j < m; ++j) {
            double v = var[j] / (double)n;
            sd[j] = std::sqrt(v);
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                out.data[i * m + j] = (X.data[i * m + j] - mean[j]) / sd[j];
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```