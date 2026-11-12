Both earlier guesses were wrong, and the source of `labnorm.normalise` is still not available. This version is a third guess, picked to fit the numbers you reported; it is not confirmed.

What the two failed runs show:
- **The centre is not the mean.** In case 001 a point with z-score 0.067 (almost exactly at the mean) is expected at 0.698.
- **The centre is not the plain median either.** Case 001 has relative errors up to 123, which a median centre with a different scale could not produce.
- **The scale is close to the MAD-based one for the larger samples.** The expected-to-MAD-result ratio is 1.13 for n=50 and 0.94 for n=150.
- **That ratio is 0.55 for n=20.** No method I considered explains this case cleanly, which is why this version may still fail.

**This version assumes:**
1. For each column, compute Q1 and Q3 with NumPy's default linear percentiles.
2. Treat values outside `[Q1 - 1.5·IQR, Q3 + 1.5·IQR]` as outliers (the usual Tukey fences).
3. Take the mean and population standard deviation (`ddof=0`) of the remaining values.
4. Standardise every value in the column, outliers included, with that mean and standard deviation.

Other parts are also guesses: `ddof=0` versus `ddof=1`, and the 1.5 fence factor. A column with no inliers gives NaN; a column whose inliers have zero spread is divided by zero, as NumPy would.

```cpp
#include "npy.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>

static double percentile_linear(const std::vector<double>& s, double q) {
    // s sorted, numpy 'linear' method
    size_t n = s.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    double idx = q / 100.0 * (double)(n - 1);
    size_t lo = (size_t)std::floor(idx);
    size_t hi = std::min(lo + 1, n - 1);
    double g = idx - (double)lo;
    double a = s[lo], b = s[hi];
    double d = b - a;
    // numpy _lerp
    double r = a + d * g;
    if (g >= 0.5) r = b - d * (1.0 - g);
    return r;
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
        size_t n = X.shape[0], m = X.shape[1];
        std::vector<double> mu(m), sd(m);
        for (size_t j = 0; j < m; ++j) {
            std::vector<double> col(n);
            for (size_t i = 0; i < n; ++i) col[i] = X.data[i * m + j];
            std::vector<double> s = col;
            std::sort(s.begin(), s.end());
            double q1 = percentile_linear(s, 25.0);
            double q3 = percentile_linear(s, 75.0);
            double iqr = q3 - q1;
            double lo = q1 - 1.5 * iqr, hi = q3 + 1.5 * iqr;
            std::vector<double> in;
            for (double v : col) if (v >= lo && v <= hi) in.push_back(v);
            double sum = 0.0;
            for (double v : in) sum += v;
            double mean = sum / (double)in.size();
            double ss = 0.0;
            for (double v : in) { double d = v - mean; ss += d * d; }
            mu[j] = mean;
            sd[j] = std::sqrt(ss / (double)in.size());
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                out.data[i * m + j] = (X.data[i * m + j] - mu[j]) / sd[j];
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```