```cpp
#include "npy.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iostream>
#include <cstdint>
#include <stdexcept>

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
    if (argc < 3) { std::cerr << "usage: prog in_dir out_dir\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], d = X.shape[1];
        if (n < 1) throw std::runtime_error("X has 0 samples");
        if (d < 1) throw std::runtime_error("X has 0 features");
        for (double v : X.data) if (!std::isfinite(v)) throw std::runtime_error("X contains non-finite values");
        size_t ln;
        if (L.ndim() == 1) ln = L.shape[0];
        else if (L.ndim() == 2 && L.shape[1] == 1) ln = L.shape[0];
        else throw std::runtime_error("labels must be 1-d");
        if (ln != n) throw std::runtime_error("inconsistent number of samples");

        // LabelEncoder
        std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        size_t K = uniq.size();
        std::vector<long> lab(n);
        for (size_t i = 0; i < n; i++)
            lab[i] = (long)(std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin());
        std::vector<long> freqs(K, 0);
        for (size_t i = 0; i < n; i++) freqs[lab[i]]++;
        if (!(1 < K && K < n)) throw std::runtime_error("Number of labels invalid. Valid values are 2 to n_samples - 1 (inclusive)");

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[i * d + k];
            XX[i] = s;
        }

        std::vector<double> intra(n), inter(n);
        std::vector<double> row(n), cd(K);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0.0;
                for (size_t k = 0; k < d; k++) dot += X.data[i * d + k] * X.data[j * d + k];
                double v = -2.0 * dot;
                v += XX[i];
                v += XX[j];
                if (!(v > 0.0)) v = (std::isnan(v) ? v : 0.0);
                if (i == j) v = 0.0;
                row[j] = std::sqrt(v);
            }
            row[i] = 0.0;
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += row[j];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = std::numeric_limits<double>::infinity();
            double mn = std::numeric_limits<double>::infinity();
            bool first = true;
            for (size_t k = 0; k < K; k++) {
                double v = cd[k] / (double)freqs[k];
                if (first) { mn = v; first = false; }
                else if (std::isnan(v) || v < mn) { if (!std::isnan(mn)) mn = v; }
            }
            inter[i] = mn;
        }

        std::vector<double> sil(n);
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freqs[lab[i]] - 1);
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double m;
            if (std::isnan(a) || std::isnan(b)) m = std::numeric_limits<double>::quiet_NaN();
            else m = std::max(a, b);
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