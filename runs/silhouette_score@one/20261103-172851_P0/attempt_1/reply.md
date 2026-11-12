```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <string>
#include <iostream>
#include <stdexcept>

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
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
    std::string in = argv[1], out = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in + "/in_labels.npy");
        if (X.ndim() != 2) throw std::runtime_error("X must be 2-d");
        size_t n = X.shape[0], d = X.shape[1];
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (d < 1) throw std::runtime_error("need at least 1 feature");
        if (!(L.ndim() == 1 || (L.ndim() == 2 && L.shape[1] == 1)))
            throw std::runtime_error("labels must be 1-d");
        if (L.shape[0] != n) throw std::runtime_error("inconsistent lengths");
        for (size_t i = 0; i < X.size(); i++)
            if (!std::isfinite(X.data[i])) throw std::runtime_error("X contains nan/inf");

        // LabelEncoder
        std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        size_t K = uniq.size();
        std::vector<long> lab(n);
        for (size_t i = 0; i < n; i++)
            lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
        std::vector<double> freqs(K, 0.0);
        std::vector<long> freqi(K, 0);
        for (size_t i = 0; i < n; i++) freqi[lab[i]]++;
        for (size_t k = 0; k < K; k++) freqs[k] = (double)freqi[k];
        if (!(1 < K && K < n)) throw std::runtime_error("Number of labels invalid");

        // chunking
        {
            long long wm = 1024LL * (1LL << 20);
            long long rowb = 8LL * (long long)n;
            long long ch = wm / rowb;
            if (ch > (long long)n) ch = n;
            if (ch < 1) throw std::runtime_error("chunk_n_rows < 1");
            if (ch < (long long)n) throw std::runtime_error("unsupported: multiple chunks");
        }

        // distances
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t j = 0; j < d; j++) { double v = X.data[i * d + j]; s += v * v; }
            XX[i] = s;
        }
        std::vector<double> D(n * n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[j * d + k];
                double v = -2.0 * s;
                v += XX[i];
                v += XX[j];
                if (!(v >= 0.0)) v = (std::isnan(v) ? v : 0.0);
                D[i * n + j] = v;
            }
        }
        for (size_t i = 0; i < n; i++) D[i * n + i] = 0.0;
        for (size_t i = 0; i < n * n; i++) D[i] = std::sqrt(D[i]);
        for (size_t i = 0; i < n; i++) D[i * n + i] = 0.0;

        // reduce
        std::vector<double> intra(n), inter(n);
        std::vector<double> cd(K);
        const double INF = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; i++) {
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += D[i * n + j];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = INF;
            double m = 0;
            for (size_t k = 0; k < K; k++) {
                double v = cd[k] / freqs[k];
                if (k == 0) m = v;
                else if (std::isnan(m) || std::isnan(v)) m = std::numeric_limits<double>::quiet_NaN();
                else if (v < m) m = v;
            }
            inter[i] = m;
        }
        std::vector<double> sil(n);
        const double DMAX = std::numeric_limits<double>::max();
        for (size_t i = 0; i < n; i++) {
            double denom = freqs[lab[i]] - 1.0;
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double mx;
            if (std::isnan(a) || std::isnan(b)) mx = std::numeric_limits<double>::quiet_NaN();
            else mx = (a > b) ? a : b;
            s /= mx;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = (s > 0) ? DMAX : -DMAX;
            sil[i] = s;
        }
        double tot = pairwise_sum(sil.data(), (long)n);
        double res = tot / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", res);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```