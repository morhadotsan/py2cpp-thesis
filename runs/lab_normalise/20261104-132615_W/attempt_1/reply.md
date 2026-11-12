```cpp
#include "npy.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double mean_of(const double* a, long n) {
    return pairwise_sum(a, n) / (double)n;
}

static double median_of(const std::vector<double>& v) {
    for (double x : v) if (std::isnan(x)) return std::nan("");
    std::vector<double> s(v);
    std::sort(s.begin(), s.end());
    long n = (long)s.size();
    long idx = n / 2;
    if (n % 2 == 1) {
        return mean_of(&s[idx], 1);
    } else {
        return mean_of(&s[idx - 1], 2);
    }
}

static double centre(const std::vector<double>& col) {
    long n = (long)col.size();
    std::vector<double> s(col);
    bool hasnan = false;
    for (double x : s) if (std::isnan(x)) hasnan = true;
    if (!hasnan) std::sort(s.begin(), s.end());
    long k = n / 8;
    if (n - 2 * k < 4) return median_of(s);
    return mean_of(&s[k], n - 2 * k);
}

static double spread(const std::vector<double>& col) {
    double med = median_of(col);
    std::vector<double> dev(col.size());
    for (size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = median_of(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = mean_of(dev.data(), (long)dev.size());
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

static double sgn(double x) {
    if (std::isnan(x)) return x;
    if (x > 0) return 1.0;
    if (x < 0) return -1.0;
    return x;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n"; return 1;
    }
    if (X.ndim() != 2 || X.shape[0] < 2) {
        std::cerr << "normalise needs a 2-d array with at least 2 rows\n"; return 1;
    }
    for (double v : X.data) if (!std::isfinite(v)) {
        std::cerr << "normalise does not accept NaN or infinite values\n"; return 1;
    }
    size_t n = X.shape[0], m = X.shape[1];
    const double clip = 4.0;
    npy::Array<double> out;
    out.shape = X.shape;
    out.data.assign(n * m, 0.0);
    std::vector<double> col(n);
    for (size_t j = 0; j < m; j++) {
        for (size_t i = 0; i < n; i++) col[i] = X.data[i * m + j];
        double c = centre(col);
        double s = spread(col);
        for (size_t i = 0; i < n; i++) {
            double z = (col[i] - c) / s;
            if (std::fabs(z) > clip) {
                z = sgn(z) * (clip + std::log1p(std::fabs(z) - clip));
            }
            out.data[i * m + j] = z;
        }
    }
    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n"; return 1;
    }
    return 0;
}
```