The first attempt's guess was wrong. The test gaps don't fit a different scale factor alone: values near the column centre also moved, so the centring is different too. That pattern points to a robust normalisation that ignores outliers, which these inputs appear to contain.

This version uses a robust z-score per column, which is a guess. It subtracts the column median and divides by 1.4826 × the median absolute deviation (MAD). Two other robust schemes would also explain the failures and I can't rule them out from these results:

- **Different MAD constant:** 0.6745 × (x − median) / MAD, or SciPy's exact 1.482602218505602. Either would differ from this version by about 1e-5 relative, more than the 1e-9 tolerance.
- **Interquartile range:** dividing by the interquartile range, as scikit-learn's `RobustScaler` does.

The median uses NumPy's rule for an even count: the mean of the two middle values. A column whose MAD is zero divides by zero and gives inf or NaN; I don't know what the real module does there.

```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

static double median(std::vector<double> v) {
    size_t n = v.size();
    if (n == 0) return NAN;
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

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
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t j = 0; j < m; ++j) {
            std::vector<double> col(n);
            for (size_t i = 0; i < n; ++i) col[i] = X.data[i * m + j];
            double med = median(col);
            std::vector<double> dev(n);
            for (size_t i = 0; i < n; ++i) dev[i] = std::fabs(col[i] - med);
            double mad = median(dev);
            double s = 1.4826 * mad;
            for (size_t i = 0; i < n; ++i)
                out.data[i * m + j] = (col[i] - med) / s;
        }
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```