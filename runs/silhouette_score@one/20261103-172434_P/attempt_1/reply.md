```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <algorithm>

// numpy-style pairwise summation (PW_BLOCKSIZE = 128)
static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: prog <in_dir> <out_dir>\n"; return 1; }
    std::string in = argv[1], out = argv[2];
    try {
        auto X = npy::load<double>(in + "/in_X.npy");
        auto L = npy::load<std::int64_t>(in + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], f = X.shape[1];
        if (L.ndim() == 2) {
            if (L.shape[1] != 1) throw std::runtime_error("labels must be 1-d");
        } else if (L.ndim() != 1) throw std::runtime_error("labels must be 1-d");
        if (L.size() != n) throw std::runtime_error("inconsistent number of samples");
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (f < 1) throw std::runtime_error("need at least 1 feature");
        for (double v : X.data) if (!std::isfinite(v)) throw std::runtime_error("X contains NaN or inf");

        // LabelEncoder
        std::map<std::int64_t, long> uniq;
        for (size_t i = 0; i < n; i++) uniq[L.data[i]] = 0;
        long idx = 0;
        for (auto& kv : uniq) kv.second = idx++;
        long nl = (long)uniq.size();
        std::vector<long> lab(n);
        for (size_t i = 0; i < n; i++) lab[i] = uniq[L.data[i]];
        std::vector<long> freq(nl, 0);
        for (size_t i = 0; i < n; i++) freq[lab[i]]++;
        if (!(1 < nl && nl < (long)n))
            throw std::runtime_error("Number of labels invalid. Valid values are 2 to n_samples - 1 (inclusive)");

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t k = 0; k < f; k++) { double v = X.data[i * f + k]; s += v * v; }
            XX[i] = s;
        }
        std::vector<double> intra(n), inter(n);
        std::vector<double> drow(n), cd(nl);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0.0;
                for (size_t k = 0; k < f; k++) dot += X.data[i * f + k] * X.data[j * f + k];
                double d = -2.0 * dot;
                d += XX[i];
                d += XX[j];
                if (d < 0.0) d = 0.0;
                if (i == j) d = 0.0;
                drow[j] = std::sqrt(d);
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += drow[j];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = std::numeric_limits<double>::infinity();
            double mn = std::numeric_limits<double>::infinity();
            bool first = true;
            for (long c = 0; c < nl; c++) {
                double v = cd[c] / (double)freq[c];
                if (first) { mn = v; first = false; }
                else if (std::isnan(v) || v < mn) { if (!std::isnan(mn)) mn = v; }
            }
            inter[i] = mn;
        }
        std::vector<double> sil(n);
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freq[lab[i]] - 1);
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double m;
            if (std::isnan(a) || std::isnan(b)) m = std::numeric_limits<double>::quiet_NaN();
            else m = a > b ? a : b;
            s /= m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
            sil[i] = s;
        }
        double total = pairwise_sum(sil.data(), (long)n);
        double result = total / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", result);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```