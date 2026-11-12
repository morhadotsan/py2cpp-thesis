```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <limits>
#include <string>
#include <stdexcept>
#include <iostream>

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

static double npmax(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return a >= b ? a : b;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        auto X = npy::load<double>(in + "/in_X.npy");
        auto L = npy::load<std::int64_t>(in + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], d = X.shape[1];
        if (L.ndim() == 2) {
            if (L.shape[1] != 1) throw std::runtime_error("labels must be 1-d");
        } else if (L.ndim() != 1) throw std::runtime_error("labels must be 1-d");
        size_t nl = L.shape[0];
        if (nl != n) throw std::runtime_error("inconsistent lengths");
        if (n < 1) throw std::runtime_error("0 samples");
        if (d < 1) throw std::runtime_error("0 features");
        for (double v : X.data) if (!std::isfinite(v)) throw std::runtime_error("X contains non-finite values");
        // label encoding
        std::vector<std::int64_t> sorted(L.data.begin(), L.data.end());
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        size_t K = sorted.size();
        std::vector<long> lab(n);
        for (size_t i = 0; i < n; i++)
            lab[i] = std::lower_bound(sorted.begin(), sorted.end(), L.data[i]) - sorted.begin();
        std::vector<long> freq(K, 0);
        for (size_t i = 0; i < n; i++) freq[lab[i]]++;
        if (!(1 < K && K < n)) throw std::runtime_error("Number of labels invalid");
        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[i * d + k];
            XX[i] = s;
        }
        std::vector<double> intra(n), inter(n);
        std::vector<double> row(n), cd(K);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0;
                for (size_t k = 0; k < d; k++) dot += X.data[i * d + k] * X.data[j * d + k];
                double v = -2.0 * dot;
                v += XX[i];
                v += XX[j];
                if (v < 0) v = 0;
                if (i == j) v = 0;
                row[j] = std::sqrt(v);
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += row[j];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = std::numeric_limits<double>::infinity();
            double mn = std::numeric_limits<double>::infinity();
            bool first = true;
            for (size_t k = 0; k < K; k++) {
                double v = cd[k] / (double)freq[k];
                if (first) { mn = v; first = false; }
                else if (std::isnan(v) || std::isnan(mn)) mn = std::numeric_limits<double>::quiet_NaN();
                else if (v < mn) mn = v;
            }
            inter[i] = mn;
        }
        std::vector<double> sil(n);
        double maxf = std::numeric_limits<double>::max();
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freq[lab[i]] - 1);
            double a = intra[i] / denom;
            double s = inter[i] - a;
            s /= npmax(a, inter[i]);
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? maxf : -maxf;
            sil[i] = s;
        }
        double tot = pairwise_sum(sil.data(), (long)n);
        double res = tot / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", res);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```