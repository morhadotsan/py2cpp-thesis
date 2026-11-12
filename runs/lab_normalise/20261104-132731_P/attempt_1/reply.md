```cpp
#include "npy.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <cstdint>

static double pairwise_sum(const double* a, std::ptrdiff_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::ptrdiff_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        std::ptrdiff_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::ptrdiff_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double np_mean(const double* a, std::size_t n) {
    double s = 0.0;
    s += pairwise_sum(a, (std::ptrdiff_t)n);
    return s / (double)n;
}

static double np_median(const std::vector<double>& v) {
    std::vector<double> s(v);
    std::sort(s.begin(), s.end());
    std::size_t n = s.size();
    std::size_t idx = n / 2;
    double r;
    if (n % 2 == 1) {
        r = np_mean(&s[idx], 1);
    } else {
        r = np_mean(&s[idx - 1], 2);
    }
    if (std::isnan(s[n - 1])) return s[n - 1];
    return r;
}

static double centre(const std::vector<double>& col) {
    std::size_t n = col.size();
    std::vector<double> s(col);
    std::sort(s.begin(), s.end());
    std::size_t k = n / 8;
    if ((long long)n - 2 * (long long)k < 4) {
        return np_median(s);
    }
    return np_mean(&s[k], n - 2 * k);
}

static double spread(const std::vector<double>& col) {
    double med = np_median(col);
    std::vector<double> dev(col.size());
    for (std::size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = np_median(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = np_mean(dev.data(), dev.size());
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    try {
        std::string in_dir = argv[1], out_dir = argv[2];
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "unsupported input shape\n";
            return 1;
        }
        for (double v : X.data) {
            if (!std::isfinite(v)) {
                std::cerr << "normalise does not accept NaN or infinite values\n";
                return 1;
            }
        }
        std::size_t R = X.shape[0], C = X.shape[1];
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.assign(R * C, 0.0);
        const double clip = 4.0;
        for (std::size_t j = 0; j < C; j++) {
            std::vector<double> col(R);
            for (std::size_t i = 0; i < R; i++) col[i] = X.data[i * C + j];
            double c = centre(col);
            double sp = spread(col);
            for (std::size_t i = 0; i < R; i++) {
                double z = (col[i] - c) / sp;
                double az = std::fabs(z);
                if (az > clip) {
                    double sg = (z > 0) ? 1.0 : ((z < 0) ? -1.0 : z);
                    z = sg * (clip + std::log1p(az - clip));
                }
                out.data[i * C + j] = z;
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