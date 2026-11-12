```cpp
#include "npy.hpp"
#include <vector>
#include <map>
#include <cmath>
#include <limits>
#include <iostream>
#include <algorithm>
#include <cfloat>

// numpy-style pairwise summation (contiguous, double)
static double pairwise_sum(const double* a, size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (size_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        size_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: prog in out\n"; return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        auto X = npy::load<double>(in + "/in_X.npy");
        auto L = npy::load<std::int64_t>(in + "/in_labels.npy");
        size_t n = X.shape[0];
        size_t d = X.shape.size() > 1 ? X.shape[1] : 1;

        // label encoding
        std::map<std::int64_t, size_t> mp;
        for (size_t i = 0; i < n; i++) mp[L.data[i]] = 0;
        size_t k = 0;
        for (auto& p : mp) p.second = k++;
        std::vector<size_t> lab(n);
        std::vector<double> freq(k, 0.0);
        std::vector<long long> freqi(k, 0);
        for (size_t i = 0; i < n; i++) { lab[i] = mp[L.data[i]]; freqi[lab[i]]++; }
        for (size_t c = 0; c < k; c++) freq[c] = (double)freqi[c];

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t j = 0; j < d; j++) { double v = X.data[i * d + j]; s += v * v; }
            XX[i] = s;
        }
        // distances
        std::vector<double> D(n * n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0.0;
                for (size_t t = 0; t < d; t++) dot += X.data[i * d + t] * X.data[j * d + t];
                double v = -2.0 * dot;
                v += XX[i];
                v += XX[j];
                if (!(v > 0.0)) v = (std::isnan(v) ? v : 0.0);
                D[i * n + j] = v;
            }
        }
        for (size_t i = 0; i < n; i++) D[i * n + i] = 0.0;
        for (size_t i = 0; i < n * n; i++) D[i] = std::sqrt(D[i]);

        std::vector<double> sil(n);
        std::vector<double> cd(k);
        const double inf = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; i++) {
            std::fill(cd.begin(), cd.end(), 0.0);
            std::vector<double> bc(k, 0.0);
            for (size_t j = 0; j < n; j++) bc[lab[j]] += D[i * n + j];
            for (size_t c = 0; c < k; c++) cd[c] += bc[c];
            double intra = cd[lab[i]];
            cd[lab[i]] = inf;
            double inter = inf;
            for (size_t c = 0; c < k; c++) {
                double v = cd[c] / freq[c];
                if (c == 0) inter = v;
                else {
                    if (std::isnan(inter) || std::isnan(v)) inter = std::numeric_limits<double>::quiet_NaN();
                    else if (v < inter) inter = v;
                }
            }
            double denom = (double)(freqi[lab[i]] - 1);
            intra = intra / denom;
            double s = inter - intra;
            double mx;
            if (std::isnan(intra) || std::isnan(inter)) mx = std::numeric_limits<double>::quiet_NaN();
            else mx = std::max(intra, inter);
            s = s / mx;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = s > 0 ? DBL_MAX : -DBL_MAX;
            sil[i] = s;
        }
        double total = pairwise_sum(sil.data(), n);
        double mean = total / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", mean);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```