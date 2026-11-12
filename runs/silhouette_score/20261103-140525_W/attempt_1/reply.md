```cpp
#include "npy.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <cstdint>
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

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        auto X = npy::load<double>(in_dir + "/in_X.npy");
        auto L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], d = X.shape[1];
        std::vector<std::int64_t> lab;
        if (L.ndim() == 1) lab = L.data;
        else if (L.ndim() == 2 && L.shape[1] == 1) lab = L.data;
        else throw std::runtime_error("labels must be 1-d");
        if (lab.size() != n) throw std::runtime_error("inconsistent lengths");
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (d < 1) throw std::runtime_error("need at least 1 feature");
        for (double v : X.data) if (!std::isfinite(v)) throw std::runtime_error("X contains NaN or inf");

        // Label encode
        std::vector<std::int64_t> uniq = lab;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        size_t K = uniq.size();
        std::vector<long> li(n);
        for (size_t i = 0; i < n; i++)
            li[i] = std::lower_bound(uniq.begin(), uniq.end(), lab[i]) - uniq.begin();
        std::vector<long> freq(K, 0);
        for (size_t i = 0; i < n; i++) freq[li[i]]++;
        if (!(1 < K && K < n)) throw std::runtime_error("Number of labels invalid");

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[i * d + k];
            XX[i] = s;
        }
        std::vector<double> intra(n), inter(n);
        std::vector<double> D(n);
        std::vector<double> cd(K);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0;
                for (size_t k = 0; k < d; k++) dot += X.data[i * d + k] * X.data[j * d + k];
                double v = -2.0 * dot;
                v += XX[i];
                v += XX[j];
                if (v < 0) v = 0;  // maximum(v,0)
                if (i == j) v = 0;
                D[j] = std::sqrt(v);
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[li[j]] += D[j];
            intra[i] = cd[li[i]];
            cd[li[i]] = std::numeric_limits<double>::infinity();
            double mn = std::numeric_limits<double>::infinity();
            bool first = true;
            for (size_t k = 0; k < K; k++) {
                double v = cd[k] / (double)freq[k];
                if (first) { mn = v; first = false; }
                else if (std::isnan(v) || v < mn) { if (!std::isnan(mn)) mn = v; }
            }
            inter[i] = mn;
        }
        std::vector<double> sil(n);
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freq[li[i]] - 1);
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double m;
            if (std::isnan(a) || std::isnan(b)) m = std::numeric_limits<double>::quiet_NaN();
            else m = (a > b) ? a : b;
            s /= m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
            sil[i] = s;
        }
        double total = pairwise_sum(sil.data(), (long)n);
        double result = total / (double)n;
        npy::save_scalar<double>(out_dir + "/out_0.npy", result);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```