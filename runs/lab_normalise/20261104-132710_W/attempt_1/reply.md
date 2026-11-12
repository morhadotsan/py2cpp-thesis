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

static double mean(const std::vector<double>& v) {
    return pairwise_sum(v.data(), (long)v.size()) / (double)v.size();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    size_t idx = n / 2;
    if (n % 2 == 1) {
        double res = -0.0;
        res += v[idx];
        return res / 1.0;
    } else {
        double res = -0.0;
        res += v[idx - 1];
        res += v[idx];
        return res / 2.0;
    }
}

static double centre(const std::vector<double>& col) {
    size_t n = col.size();
    std::vector<double> s = col;
    std::sort(s.begin(), s.end());
    size_t k = n / 8;
    if ((long)n - 2 * (long)k < 4) return median(s);
    std::vector<double> sub(s.begin() + k, s.begin() + (n - k));
    return mean(sub);
}

static double spread(const std::vector<double>& col) {
    double med = median(col);
    std::vector<double> dev(col.size());
    for (size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = median(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = mean(dev);
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

static double signd(double x) {
    if (x > 0) return 1.0;
    if (x < 0) return -1.0;
    return x;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n";
            return 1;
        }
        for (size_t i = 0; i < X.size(); i++) {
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
            double s = spread(col);
            for (size_t i = 0; i < R; i++) {
                double z = (col[i] - c) / s;
                if (std::fabs(z) > clip) {
                    z = signd(z) * (clip + std::log1p(std::fabs(z) - clip));
                }
                out.data[i * C + j] = z;
            }
        }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```