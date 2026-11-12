```cpp
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <iostream>
#include "npy.hpp"

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int t = 0; t < 8; t++) r[t] = a[t];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int t = 0; t < 8; t++) r[t] += a[i + t];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double np_mean(const double* a, long n) {
    return pairwise_sum(a, n) / (double)n;
}

static double np_median(const std::vector<double>& v) {
    long sz = (long)v.size();
    for (double x : v) if (std::isnan(x)) return NAN;
    std::vector<double> s(v);
    std::sort(s.begin(), s.end());
    long index = sz / 2;
    if (sz % 2 == 1) {
        double sum = -0.0 + s[index];
        return sum / 1.0;
    } else {
        double sum = -0.0;
        sum += s[index - 1];
        sum += s[index];
        return sum / 2.0;
    }
}

static double centre(const std::vector<double>& col) {
    long n = (long)col.size();
    std::vector<double> s(col);
    bool hasnan = false;
    for (double x : s) if (std::isnan(x)) hasnan = true;
    if (!hasnan) std::sort(s.begin(), s.end());
    long k = n / 8;
    if (n - 2 * k < 4) return np_median(s);
    return np_mean(s.data() + k, n - 2 * k);
}

static double spread(const std::vector<double>& col) {
    double med = np_median(col);
    std::vector<double> dev(col.size());
    for (size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = np_median(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = np_mean(dev.data(), (long)dev.size());
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

static double signd(double x) {
    if (std::isnan(x)) return x;
    if (x > 0) return 1.0;
    if (x < 0) return -1.0;
    return x;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: prog in_dir out_dir\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n";
            return 1;
        }
        for (size_t i = 0; i < X.data.size(); i++) {
            if (!std::isfinite(X.data[i])) {
                std::cerr << "normalise does not accept NaN or infinite values\n";
                return 1;
            }
        }
        size_t R = X.shape[0], C = X.shape[1];
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.assign(R * C, 0.0);
        const double clip = 4.0;
        for (size_t j = 0; j < C; j++) {
            std::vector<double> col(R);
            for (size_t i = 0; i < R; i++) col[i] = X.data[i * C + j];
            double c = centre(col);
            double sp = spread(col);
            for (size_t i = 0; i < R; i++) {
                double z = (col[i] - c) / sp;
                double o = z;
                if (std::fabs(z) > clip) {
                    o = signd(z) * (clip + std::log1p(std::fabs(z) - clip));
                }
                out.data[i * C + j] = o;
            }
        }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```