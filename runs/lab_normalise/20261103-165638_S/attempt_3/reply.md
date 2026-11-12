The previous outputs could not have come from any per-column scaling. In both attempts some values near zero differed by a relative error of 40–120. With the same centre per column, that error would be a fixed ratio, so `normalise` centres each column on neither the mean nor the median. A per-column z-score is also bounded by √(n−1) ≈ 4.36 for 20 rows, yet the expected value is −6.1.

A z-score over the whole array fits both observations, so this version uses `(X - X.mean()) / X.std()` over all elements. This is still a guess, because the `labnorm` source is not shown. Sums use NumPy's pairwise summation so the rounding matches closely.

```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// Assumed behaviour of labnorm.normalise (source not shown): global z-score
// (X - X.mean()) / X.std()  over all elements, ddof=0.

static double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; ++i) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        std::size_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    } else {
        std::size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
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
        std::size_t N = X.data.size();
        double mean = pairwise_sum(X.data.data(), N) / (double)N;
        std::vector<double> sq(N);
        for (std::size_t i = 0; i < N; ++i) {
            double d = X.data[i] - mean;
            sq[i] = d * d;
        }
        double sd = std::sqrt(pairwise_sum(sq.data(), N) / (double)N);
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(N);
        for (std::size_t i = 0; i < N; ++i) out.data[i] = (X.data[i] - mean) / sd;
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```