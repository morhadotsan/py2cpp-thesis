```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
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

static int fail(const std::string& m) {
    std::cerr << m << std::endl;
    return 1;
}

int main(int argc, char** argv) {
    if (argc != 3) return fail("usage: prog in_dir out_dir");
    std::string in = argv[1], out = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in + "/in_X.npy");
        npy::Array<std::int64_t> L = npy::load<std::int64_t>(in + "/in_labels.npy");
        if (X.ndim() != 2) return fail("X must be 2-d");
        size_t n = X.shape[0], d = X.shape[1];
        if (n < 1) return fail("X has 0 samples");
        if (d < 1) return fail("X has 0 features");
        size_t ln;
        if (L.ndim() == 1) ln = L.shape[0];
        else if (L.ndim() == 2 && L.shape[1] == 1) ln = L.shape[0];
        else return fail("labels must be 1-d");
        if (ln != n) return fail("inconsistent lengths");
        for (size_t i = 0; i < X.size(); i++)
            if (!std::isfinite(X.data[i])) return fail("X contains non-finite values");

        // Label encode
        std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        size_t K = uniq.size();
        std::vector<long> lab(n);
        for (size_t i = 0; i < n; i++)
            lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
        std::vector<long> freq(K, 0);
        for (size_t i = 0; i < n; i++) freq[lab[i]]++;
        if (!(1 < K && K < n)) return fail("Number of labels is invalid; valid values are 2 to n_samples - 1");

        // chunking
        long long row_bytes = 8LL * (long long)n;
        long long chunk = (1024LL * (1LL << 20)) / row_bytes;
        if (chunk > (long long)n) chunk = n;
        if (chunk < 1) return fail("chunk_n_rows < 1");
        if (chunk < (long long)n) return fail("unsupported: multiple chunks");

        // row norms
        std::vector<double> XX(n);
        for (size_t i = 0; i < n; i++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[i * d + k];
            XX[i] = s;
        }
        std::vector<double> D(n * n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                double g = 0.0;
                for (size_t k = 0; k < d; k++) g += X.data[i * d + k] * X.data[j * d + k];
                double v = -2.0 * g;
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
        const double inf = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; i++) {
            std::fill(cd.begin(), cd.end(), 0.0);
            for (size_t j = 0; j < n; j++) cd[lab[j]] += D[i * n + j];
            for (size_t k = 0; k < K; k++) cd[k] = 0.0 + cd[k];
            intra[i] = cd[lab[i]];
            cd[lab[i]] = inf;
            double m = 0;
            bool first = true;
            for (size_t k = 0; k < K; k++) {
                double v = cd[k] / (double)freq[k];
                if (first) { m = v; first = false; }
                else if (std::isnan(m)) {}
                else if (std::isnan(v) || v < m) m = v;
            }
            inter[i] = m;
        }
        std::vector<double> sil(n);
        const double dmax = std::numeric_limits<double>::max();
        for (size_t i = 0; i < n; i++) {
            double denom = (double)(freq[lab[i]] - 1);
            double a = intra[i] / denom;
            double b = inter[i];
            double s = b - a;
            double mx;
            if (std::isnan(a) || std::isnan(b)) mx = std::numeric_limits<double>::quiet_NaN();
            else mx = (a >= b) ? a : b;
            s = s / mx;
            if (std::isnan(s)) s = 0.0;
            else if (std::isinf(s)) s = (s > 0) ? dmax : -dmax;
            sil[i] = s;
        }
        double tot = pairwise_sum(sil.data(), (long)n);
        double res = tot / (double)n;
        npy::save_scalar<double>(out + "/out_0.npy", res);
    } catch (const std::exception& e) {
        return fail(std::string("error: ") + e.what());
    }
    return 0;
}
```