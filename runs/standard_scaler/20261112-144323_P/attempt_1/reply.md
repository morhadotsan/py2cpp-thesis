```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// Pairwise summation as in numpy (loops_utils.h.src)
static double pairwise_sum(const double* a, std::int64_t n, std::int64_t stride) {
    if (n < 8) {
        double res = -0.0;
        for (std::int64_t i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k * stride];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[(i + k) * stride];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        std::int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

// np.sum(X, axis=0) for C-contiguous (n, m) array
static std::vector<double> colsum(const std::vector<double>& d, std::size_t n, std::size_t m) {
    std::vector<double> out(m, 0.0);
    if (n == 0) return out;
    if (m == 1) {
        double acc = d[0];
        if (n > 1) acc += pairwise_sum(d.data() + 1, (std::int64_t)(n - 1), 1);
        out[0] = acc;
        return out;
    }
    for (std::size_t j = 0; j < m; j++) out[j] = d[j];
    for (std::size_t i = 1; i < n; i++)
        for (std::size_t j = 0; j < m; j++) out[j] += d[i * m + j];
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
    } catch (const std::exception& e) {
        std::cerr << "load error: " << e.what() << "\n";
        return 1;
    }
    if (X.ndim() == 0) {
        std::cerr << "Expected 2D array, got scalar array instead\n";
        return 1;
    }
    if (X.ndim() == 1) {
        std::cerr << "Expected 2D array, got 1D array instead\n";
        return 1;
    }
    if (X.ndim() >= 3) {
        std::cerr << "Found array with dim " << X.ndim() << ", while dim <= 2 is required by StandardScaler.\n";
        return 1;
    }
    std::size_t n = X.shape[0], m = X.shape[1];
    // finiteness check (allow-nan)
    for (std::size_t i = 0; i < X.data.size(); i++) {
        if (std::isinf(X.data[i])) {
            std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
            return 1;
        }
    }
    if (n < 1) {
        std::cerr << "Found array with 0 sample(s) while a minimum of 1 is required by StandardScaler.\n";
        return 1;
    }
    if (m < 1) {
        std::cerr << "Found array with 0 feature(s) while a minimum of 1 is required by StandardScaler.\n";
        return 1;
    }

    const std::vector<double>& D = X.data;
    bool anynan = false;
    for (double v : D) if (std::isnan(v)) { anynan = true; break; }

    auto sum_op = [&](const std::vector<double>& a) {
        if (anynan) {
            std::vector<double> c(a);
            for (auto& v : c) if (std::isnan(v)) v = 0.0;
            return colsum(c, n, m);
        }
        return colsum(a, n, m);
    };

    std::vector<double> new_sum = sum_op(D);
    std::vector<double> maskf(n * m);
    for (std::size_t i = 0; i < n * m; i++) maskf[i] = std::isnan(D[i]) ? 1.0 : 0.0;
    std::vector<double> nan_cnt = sum_op(maskf);
    std::vector<double> cnt(m), mean(m), T(m);
    for (std::size_t j = 0; j < m; j++) {
        cnt[j] = (double)n - nan_cnt[j];
        double updated = 0.0 + cnt[j];
        cnt[j] = updated;
        mean[j] = (0.0 + new_sum[j]) / updated;
        T[j] = new_sum[j] / cnt[j];
    }
    std::vector<double> temp(n * m);
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < m; j++) temp[i * m + j] = D[i * m + j] - T[j];
    std::vector<double> correction = sum_op(temp);
    for (auto& v : temp) v = v * v;
    std::vector<double> nuv = sum_op(temp);
    std::vector<double> var(m), scale(m);
    const double eps = std::numeric_limits<double>::epsilon();
    for (std::size_t j = 0; j < m; j++) {
        nuv[j] -= correction[j] * correction[j] / cnt[j];
        var[j] = nuv[j] / cnt[j];
        double ns = cnt[j];
        double t = ns * mean[j] * eps;
        double ub = ns * eps * var[j] + t * t;
        bool constant = var[j] <= ub;
        scale[j] = std::sqrt(var[j]);
        if (constant) scale[j] = 1.0;
    }
    npy::Array<double> out;
    out.shape = {n, m};
    out.data.resize(n * m);
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < m; j++) {
            double v = D[i * m + j] - mean[j];
            v /= scale[j];
            out.data[i * m + j] = v;
        }
    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "save error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```