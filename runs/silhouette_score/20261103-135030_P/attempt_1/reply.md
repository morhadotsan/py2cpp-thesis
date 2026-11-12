```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>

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
    try {
        if (argc < 3) throw std::runtime_error("usage: prog <in_dir> <out_dir>");
        std::string in_dir = argv[1], out_dir = argv[2];
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], f = X.shape[1];
        if (L.ndim() == 2 && L.shape[1] == 1) {
            // column_or_1d accepts (n,1)
        } else if (L.ndim() != 1) throw std::runtime_error("labels must be 1-d");
        if (n < 1) throw std::runtime_error("Found array with 0 sample(s)");
        if (f < 1) throw std::runtime_error("Found array with 0 feature(s)");
        if (L.size() != n) throw std::runtime_error("inconsistent numbers of samples");
        for (size_t i = 0; i < X.size(); i++)
            if (!std::isfinite(X.data[i])) throw std::runtime_error("Input contains NaN or infinity");

        // LabelEncoder
        std::vector<size_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return L.data[a] < L.data[b]; });
        std::vector<long> lab(n);
        long cls = -1;
        for (size_t k = 0; k < n; k++) {
            if (k == 0 || L.data[perm[k]] != L.data[perm[k - 1]]) cls++;
            lab[perm[k]] = cls;
        }
        size_t n_labels = (size_t)(cls + 1);
        std::vector<long> freqs(n_labels, 0);
        for (size_t i = 0; i < n; i++) freqs[lab[i]]++;
        if (!(1 < n_labels && n_labels < n))
            throw std::runtime_error("Number of labels is " + std::to_string(n_labels) +
                                     ". Valid values are 2 to n_samples - 1 (inclusive)");

        // chunking
        long long chunk = (long long)((1024.0 * 1048576.0) / (double)(8 * n));
        chunk = (long long)std::floor(1024.0 * 1048576.0 / (double)(8 * n));
        if (chunk > (long long)n) chunk = n;
        if (chunk < 1) chunk = 1;
        if ((size_t)chunk < n) throw std::runtime_error("unsupported: chunked pairwise distances");

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t k = 0; k < f; k++) { double v = X.data[i * f + k]; s += v * v; }
            XX[i] = s;
        }
        std::vector<double> intra(n), inter(n);
        std::vector<double> drow(n), cd(n_labels);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double dot = 0.0;
                for (size_t k = 0; k < f; k++) dot += X.data[i * f + k] * X.data[j * f + k];
                double d = -2.0 * dot;
                d += XX[i];
                d += XX[j];
                if (!(d > 0.0)) d = (std::isnan(d) ? d : 0.0);
                if (i == j) d = 0.0;
                drow[j] = std::sqrt(d);
            }
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += drow[j];
            long li = lab[i];
            intra[i] = cd[li];
            cd[li] = std::numeric_limits<double>::infinity();
            double mn = std::numeric_limits<double>::infinity();
            bool first = true;
            for (size_t c = 0; c < n_labels; c++) {
                double v = cd[c] / (double)freqs[c];
                if (first) { mn = v; first = false; }
                else if (std::isnan(mn) || std::isnan(v)) mn = std::nan("");
                else if (v < mn) mn = v;
            }
            inter[i] = mn;
        }
        std::vector<double> sil(n);
        const double maxf = std::numeric_limits<double>::max();
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freqs[lab[i]] - 1);
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double m;
            if (std::isnan(a) || std::isnan(b)) m = std::nan("");
            else m = std::max(a, b);
            s /= m;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = (s > 0) ? maxf : -maxf;
            sil[i] = s;
        }
        double total = pairwise_sum(sil.data(), (long)n);
        double result = total / (double)n;
        npy::save_scalar<double>(out_dir + "/out_0.npy", result);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
```