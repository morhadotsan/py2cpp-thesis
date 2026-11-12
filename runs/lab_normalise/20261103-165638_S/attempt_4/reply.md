This is still a guess: the `labnorm` source is not shown, and the three earlier attempts only ruled things out.

- **Centre:** values near zero disagreed strongly against both the column mean and the column median. So the centre is some other robust estimate.
- **Scale:** an expected value of −6.1 with only 20 rows cannot come from any standard-deviation scaling of the whole column, which is capped near 4.6. So the scale comes from a cleaned subset.

I've assumed iterative 3-sigma clipping per column, as in astropy's `sigma_clipped_stats` defaults:

- Each pass computes the median and the standard deviation (ddof=0) of the values still kept.
- It then drops values outside median ± 3·std.
- It stops when nothing changes or after 5 passes.

The output is (X − clipped mean) / clipped std, applied to all values.

```cpp
#include "npy.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// Assumed behaviour of labnorm.normalise (source not shown):
// per column, astropy-style sigma clipping (sigma=3, maxiters=5, cenfunc=median,
// stdfunc=std), then (X - clipped_mean) / clipped_std applied to all values.

static double median_of(std::vector<double> v) {
    std::size_t n = v.size();
    if (n == 0) return NAN;
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

static double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s / (double)v.size();
}

static double std_of(const std::vector<double>& v) {
    double m = mean_of(v);
    double s = 0.0;
    for (double x : v) {
        double d = x - m;
        s += d * d;
    }
    return std::sqrt(s / (double)v.size());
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
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (std::size_t j = 0; j < m; ++j) {
            std::vector<double> kept(n);
            for (std::size_t i = 0; i < n; ++i) kept[i] = X.data[i * m + j];
            int iter = 0;
            std::size_t nchanged = 1;
            while (nchanged != 0 && iter < 5 && !kept.empty()) {
                ++iter;
                std::size_t size = kept.size();
                double cen = median_of(kept);
                double sd = std_of(kept);
                double lo = cen - 3.0 * sd, hi = cen + 3.0 * sd;
                std::vector<double> nk;
                nk.reserve(size);
                for (double x : kept)
                    if (x >= lo && x <= hi) nk.push_back(x);
                nchanged = size - nk.size();
                kept.swap(nk);
            }
            double mu = kept.empty() ? NAN : mean_of(kept);
            double sd = kept.empty() ? NAN : std_of(kept);
            for (std::size_t i = 0; i < n; ++i)
                out.data[i * m + j] = (X.data[i * m + j] - mu) / sd;
        }
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```