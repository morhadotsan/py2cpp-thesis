```cpp
#include "npy.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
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

static double mean_of(const std::vector<double>& v, size_t start, size_t cnt) {
    double s = pairwise_sum(v.data() + start, (long)cnt);
    return s / (double)cnt;
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    size_t idx = n / 2;
    if (n % 2 == 1) {
        return mean_of(v, idx, 1);
    } else {
        return mean_of(v, idx - 1, 2);
    }
}

static double centre(const std::vector<double>& col) {
    size_t n = col.size();
    std::vector<double> s = col;
    std::sort(s.begin(), s.end());
    size_t k = n / 8;
    if ((long)n - 2 * (long)k < 4) return median_of(s);
    return mean_of(s, k, n - 2 * k);
}

static double spread(const std::vector<double>& col) {
    double med = median_of(col);
    std::vector<double> dev(col.size());
    for (size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = median_of(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = mean_of(dev, 0, dev.size());
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "unsupported input shape\n"; return 1;
        }
        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isfinite(X.data[i])) {
                std::cerr << "normalise does not accept NaN or infinite values\n"; return 1;
            }
        }
        size_t n = X.shape[0], m = X.shape[1];
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.assign(n * m, 0.0);
        const double clip = 4.0;
        for (size_t j = 0; j < m; j++) {
            std::vector<double> col(n);
            for (size_t i = 0; i < n; i++) col[i] = X.data[i * m + j];
            double c = centre(col);
            double s = spread(col);
            for (size_t i = 0; i < n; i++) {
                double z = (col[i] - c) / s;
                double az = std::fabs(z);
                if (az > clip) {
                    double sg = (z > 0) ? 1.0 : ((z < 0) ? -1.0 : 0.0);
                    z = sg * (clip + std::log1p(az - clip));
                }
                out.data[i * m + j] = z;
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