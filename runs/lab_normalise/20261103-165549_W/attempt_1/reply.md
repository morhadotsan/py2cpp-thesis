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

static double npmean(const double* a, long n) {
    double s = 0.0 + pairwise_sum(a, n);
    return s / (double)n;
}

static double npmedian(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    long n = (long)v.size();
    long idx = n / 2;
    if (n % 2 == 1) {
        double t[1] = {v[idx]};
        return npmean(t, 1);
    } else {
        double t[2] = {v[idx - 1], v[idx]};
        return npmean(t, 2);
    }
}

static double centre(const std::vector<double>& col) {
    long n = (long)col.size();
    std::vector<double> s(col);
    std::sort(s.begin(), s.end());
    long k = n / 8;
    if (n - 2 * k < 4) return npmedian(s);
    return npmean(s.data() + k, n - 2 * k);
}

static double spread(const std::vector<double>& col) {
    double med = npmedian(col);
    std::vector<double> dev(col.size());
    for (size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = npmedian(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = npmean(dev.data(), (long)dev.size());
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        npy::Array<double> X = npy::load<double>(in + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n"; return 1;
        }
        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isfinite(X.data[i])) {
                std::cerr << "normalise does not accept NaN or infinite values\n"; return 1;
            }
        }
        size_t R = X.shape[0], C = X.shape[1];
        npy::Array<double> O;
        O.shape = X.shape;
        O.data.assign(R * C, 0.0);
        const double clip = 4.0;
        for (size_t j = 0; j < C; j++) {
            std::vector<double> col(R);
            for (size_t i = 0; i < R; i++) col[i] = X.data[i * C + j];
            double c = centre(col);
            double s = spread(col);
            for (size_t i = 0; i < R; i++) {
                double z = (col[i] - c) / s;
                if (std::fabs(z) > clip) {
                    double sg = z > 0 ? 1.0 : (z < 0 ? -1.0 : 0.0);
                    z = sg * (clip + std::log1p(std::fabs(z) - clip));
                }
                O.data[i * C + j] = z;
            }
        }
        npy::save<double>(out + "/out_0.npy", O);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```