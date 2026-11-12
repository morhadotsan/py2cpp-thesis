The source of `labnorm.normalise` is not shown, so this version is a guess. The results rule out per-column z-scores. The outputs are about 2.6× larger than z-scores, and in one case they are centred very differently from the mean. That pattern fits a robust z-score: (x − column median) / (1.4826 · MAD). This scaling matches scipy's `median_abs_deviation(scale='normal')`, i.e. 1/Φ⁻¹(3/4).

The data don't settle it between this and two close variants. If this still fails, the next candidates are raw MAD without the 1.4826 factor, or the interquartile range (q75 − q25, as in scikit-learn's `RobustScaler`).

```cpp
#include "npy.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// Assumed behaviour of labnorm.normalise (source not shown): robust z-score per column,
// (x - median) / (MAD / Phi^{-1}(3/4)), i.e. scipy median_abs_deviation(scale='normal').

static double median_of(std::vector<double> v) {
    std::size_t n = v.size();
    if (n == 0) return NAN;
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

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
        const double q = 0.6744897501960817;  // Phi^{-1}(0.75)
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (std::size_t j = 0; j < m; ++j) {
            std::vector<double> col(n);
            for (std::size_t i = 0; i < n; ++i) col[i] = X.data[i * m + j];
            double med = median_of(col);
            std::vector<double> dev(n);
            for (std::size_t i = 0; i < n; ++i) dev[i] = std::fabs(col[i] - med);
            double mad = median_of(dev) / q;
            for (std::size_t i = 0; i < n; ++i)
                out.data[i * m + j] = (col[i] - med) / mad;
        }
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```