```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <limits>
#include <string>
#include <map>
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

static int fail(const std::string& m) {
    std::cerr << m << std::endl;
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 3) return fail("usage");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> X;
    npy::Array<std::int64_t> L;
    try {
        X = npy::load<double>(in + "/in_X.npy");
        L = npy::load<std::int64_t>(in + "/in_labels.npy");
    } catch (std::exception& e) {
        return fail(e.what());
    }
    if (X.ndim() != 2) return fail("X must be 2d");
    if (L.ndim() != 1) return fail("labels must be 1d");
    long n = (long)X.shape[0], d = (long)X.shape[1];
    if (n < 1) return fail("no samples");
    if (d < 1) return fail("no features");
    if ((long)L.shape[0] != n) return fail("inconsistent lengths");
    for (double v : X.data) if (!std::isfinite(v)) return fail("non-finite X");

    // label encode
    std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    long k = (long)uniq.size();
    std::vector<long> lab(n);
    for (long i = 0; i < n; i++)
        lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
    std::vector<double> freq(k, 0.0);
    std::vector<long> freqi(k, 0);
    for (long i = 0; i < n; i++) freqi[lab[i]]++;
    for (long c = 0; c < k; c++) freq[c] = (double)freqi[c];
    if (!(1 < k && k < n)) return fail("Number of labels is invalid");

    // chunking
    long long row_bytes = 8LL * n;
    long long chunk = (1024LL * (1LL << 20)) / row_bytes;
    if (chunk > n) chunk = n;
    if (chunk < 1) return fail("chunk too small");
    if (chunk < n) return fail("unsupported: multiple chunks");

    // row norms
    std::vector<double> XX(n);
    for (long i = 0; i < n; i++) {
        double s = 0.0;
        for (long j = 0; j < d; j++) { double v = X.data[i * d + j]; s += v * v; }
        XX[i] = s;
    }
    std::vector<double> intra(n), inter(n);
    std::vector<double> row(n), cd(k);
    for (long i = 0; i < n; i++) {
        for (long j = 0; j < n; j++) {
            double dot = 0.0;
            for (long t = 0; t < d; t++) dot += X.data[i * d + t] * X.data[j * d + t];
            double v = -2.0 * dot;
            v += XX[i];
            v += XX[j];
            if (v < 0.0) v = 0.0;
            if (i == j) v = 0.0;
            row[j] = std::sqrt(v);
        }
        row[i] = 0.0;
        std::fill(cd.begin(), cd.end(), 0.0);
        for (long j = 0; j < n; j++) cd[lab[j]] += row[j];
        intra[i] = cd[lab[i]];
        cd[lab[i]] = std::numeric_limits<double>::infinity();
        double mn = std::numeric_limits<double>::infinity();
        bool first = true;
        for (long c = 0; c < k; c++) {
            double v = cd[c] / freq[c];
            if (first) { mn = v; first = false; }
            else if (std::isnan(mn) || std::isnan(v)) mn = std::numeric_limits<double>::quiet_NaN();
            else if (v < mn) mn = v;
        }
        inter[i] = mn;
    }
    std::vector<double> sil(n);
    for (long i = 0; i < n; i++) {
        double denom = (double)(freqi[lab[i]] - 1);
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
    double total = pairwise_sum(sil.data(), n);
    double res = total / (double)n;
    try {
        npy::save_scalar<double>(out + "/out_0.npy", res);
    } catch (std::exception& e) {
        return fail(e.what());
    }
    return 0;
}
```