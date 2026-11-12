// npy.hpp - minimal reader/writer for NumPy .npy files.
//
// Supports little-endian, C-order arrays of float64, int64 and int32,
// including 0-d arrays (scalars). Header only, C++17, no dependencies.
//
//   auto x = npy::load<double>("in_x.npy");        // x.shape, x.data
//   npy::save("out_0.npy", npy::Array<double>{{n}, values});
//   npy::save_scalar("out_1.npy", 3.5);
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace npy {

template <typename T>
struct Array {
    std::vector<std::size_t> shape;  // empty for a 0-d array
    std::vector<T> data;             // row-major (C order)

    std::size_t ndim() const { return shape.size(); }
    std::size_t size() const {
        std::size_t n = 1;
        for (std::size_t d : shape) n *= d;
        return n;
    }
    T& operator[](std::size_t i) { return data[i]; }
    const T& operator[](std::size_t i) const { return data[i]; }
    // Element (i, j) of a 2-d array.
    T& at(std::size_t i, std::size_t j) { return data[i * shape[1] + j]; }
    const T& at(std::size_t i, std::size_t j) const { return data[i * shape[1] + j]; }
};

namespace detail {

template <typename T> const char* descr();
template <> inline const char* descr<double>() { return "<f8"; }
template <> inline const char* descr<std::int64_t>() { return "<i8"; }
template <> inline const char* descr<std::int32_t>() { return "<i4"; }

inline void check_little_endian() {
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("npy: big-endian machines are not supported");
}

// Text of the value after 'key': in the header dict.
inline std::string field(const std::string& header, const std::string& key, const std::string& path) {
    const std::size_t at = header.find("'" + key + "':");
    if (at == std::string::npos) throw std::runtime_error("npy: no '" + key + "' in header of " + path);
    std::size_t start = at + key.size() + 3;
    while (start < header.size() && header[start] == ' ') ++start;
    if (header[start] == '(') return header.substr(start, header.find(')', start) - start + 1);
    const std::size_t end = header.find_first_of(",}", start);
    return header.substr(start, end - start);
}

inline std::vector<std::size_t> parse_shape(const std::string& text) {
    std::vector<std::size_t> shape;  // text looks like "()", "(3,)" or "(3, 4)"
    std::size_t i = 1;
    while (i < text.size()) {
        if (text[i] >= '0' && text[i] <= '9') {
            std::size_t j = i;
            while (j < text.size() && text[j] >= '0' && text[j] <= '9') ++j;
            shape.push_back(std::stoull(text.substr(i, j - i)));
            i = j;
        } else {
            ++i;
        }
    }
    return shape;
}

}  // namespace detail

template <typename T>
Array<T> load(const std::string& path) {
    detail::check_little_endian();
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("npy: cannot open " + path);

    char magic[6];
    unsigned char version[2];
    in.read(magic, 6);
    in.read(reinterpret_cast<char*>(version), 2);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("npy: not a .npy file: " + path);

    std::uint32_t header_len = 0;
    const int len_bytes = version[0] == 1 ? 2 : 4;
    for (int i = 0; i < len_bytes; ++i) header_len |= static_cast<std::uint32_t>(in.get()) << (8 * i);
    std::string header(header_len, ' ');
    in.read(&header[0], header_len);
    if (!in) throw std::runtime_error("npy: truncated header in " + path);

    const std::string descr = detail::field(header, "descr", path);
    if (descr != std::string("'") + detail::descr<T>() + "'")
        throw std::runtime_error("npy: " + path + " has dtype " + descr + ", expected '" + detail::descr<T>() + "'");
    if (detail::field(header, "fortran_order", path) != "False")
        throw std::runtime_error("npy: " + path + " is in Fortran order; only C order is supported");

    Array<T> a;
    a.shape = detail::parse_shape(detail::field(header, "shape", path));
    a.data.resize(a.size());
    in.read(reinterpret_cast<char*>(a.data.data()), static_cast<std::streamsize>(a.size() * sizeof(T)));
    if (!in) throw std::runtime_error("npy: " + path + " holds fewer values than its shape says");
    return a;
}

template <typename T>
void save(const std::string& path, const Array<T>& a) {
    detail::check_little_endian();
    if (a.data.size() != a.size()) throw std::runtime_error("npy: data size does not match shape for " + path);

    std::string shape = "(";
    for (std::size_t i = 0; i < a.shape.size(); ++i) {
        shape += std::to_string(a.shape[i]);
        if (a.shape.size() == 1) shape += ",";
        else if (i + 1 < a.shape.size()) shape += ", ";
    }
    shape += ")";

    std::string header = std::string("{'descr': '") + detail::descr<T>() + "', 'fortran_order': False, 'shape': " + shape + ", }";
    const std::size_t unpadded = 10 + header.size() + 1;  // magic + version + length + header + '\n'
    header += std::string((64 - unpadded % 64) % 64, ' ') + "\n";

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("npy: cannot write " + path);
    out.write("\x93NUMPY\x01\x00", 8);
    const std::uint16_t len = static_cast<std::uint16_t>(header.size());
    out.put(static_cast<char>(len & 0xff));
    out.put(static_cast<char>(len >> 8));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(a.data.data()), static_cast<std::streamsize>(a.data.size() * sizeof(T)));
    if (!out) throw std::runtime_error("npy: failed writing " + path);
}

template <typename T>
void save_scalar(const std::string& path, T value) {
    save(path, Array<T>{{}, {value}});
}

}  // namespace npy
