#pragma once
// Minimal in-house test framework (no external dependency).
//
//   TEST(name)                 a normal test; must pass.
//   KNOWN_BUG(name, "why")     asserts the CORRECT behaviour of a known bug.
//                              Expected to fail (XFAIL). If it starts passing
//                              (XPASS), the bug is fixed: change it to TEST.
//   KNOWN_CRASH(name, "why")   a bug that crashes the process; registered and
//                              reported, but never run.

#include <chrono>
#include <filesystem>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace vt {

enum class Kind { Normal, KnownBug, KnownCrash };

struct Case {
    std::string name;
    std::function<void()> fn;
    Kind kind;
    std::string note;
};

inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}

struct Reg {
    Reg(const char* n, std::function<void()> f, Kind k = Kind::Normal, const char* note = "") {
        registry().push_back({n, std::move(f), k, note});
    }
};

struct Failure {
    std::string msg;
};

// Unique path in the system temp folder for a throwaway SQLite file.
inline std::string tempDbPath(const std::string& tag) {
    static int counter = 0;
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto p = std::filesystem::temp_directory_path() /
             ("vf_test_" + tag + "_" + std::to_string(stamp) + "_" + std::to_string(++counter) + ".db");
    return p.string();
}

// Removes a SQLite file and its WAL side files.
inline void removeFile(const std::string& path) {
    std::error_code ec;
    for (const char* suffix : {"", "-wal", "-shm"})
        std::filesystem::remove(path + suffix, ec);
}

} // namespace vt

#define VT_CAT2(a, b) a##b
#define VT_CAT(a, b) VT_CAT2(a, b)

#define TEST(name)                                                    \
    static void name();                                               \
    static vt::Reg VT_CAT(vt_reg_, name)(#name, name);                \
    static void name()

#define KNOWN_BUG(name, why)                                          \
    static void name();                                               \
    static vt::Reg VT_CAT(vt_reg_, name)(#name, name, vt::Kind::KnownBug, why); \
    static void name()

#define KNOWN_CRASH(name, why)                                        \
    static vt::Reg VT_CAT(vt_reg_, name)(#name, [] {}, vt::Kind::KnownCrash, why)

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond))                                                                  \
            throw vt::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                              ": CHECK(" #cond ") failed"};                           \
    } while (0)

#define CHECK_EQ(a, b)                                                                \
    do {                                                                              \
        /* copy, don't bind: `a` may refer into a temporary (e.g. db.all()[0].id) */  \
        const auto vt_a = (a);                                                        \
        const auto vt_b = (b);                                                        \
        if (!(vt_a == vt_b)) {                                                        \
            std::ostringstream vt_s;                                                  \
            vt_s << __FILE__ << ":" << __LINE__ << ": CHECK_EQ(" #a ", " #b ")"        \
                 << " got [" << vt_a << "] vs [" << vt_b << "]";                      \
            throw vt::Failure{vt_s.str()};                                            \
        }                                                                             \
    } while (0)
