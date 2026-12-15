// Test runner. Usage: vf_tests [name-filter]
// Output from the code under test (cout/cerr) is captured and only shown
// when a test fails, so the report stays readable.

#include "test_framework.h"

#include <cstdio>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    std::string filter = argc > 1 ? argv[1] : "";
    int pass = 0, fail = 0, xfail = 0, xpass = 0, skipped = 0;
    std::vector<std::string> failures, xpasses, crashes;

    for (auto& c : vt::registry()) {
        if (!filter.empty() && c.name.find(filter) == std::string::npos)
            continue;

        if (c.kind == vt::Kind::KnownCrash) {
            std::printf("SKIP   %-48s known crash: %s\n", c.name.c_str(), c.note.c_str());
            crashes.push_back(c.name);
            skipped++;
            continue;
        }

        std::ostringstream captured;
        auto* oldOut = std::cout.rdbuf(captured.rdbuf());
        auto* oldErr = std::cerr.rdbuf(captured.rdbuf());

        std::string error;
        try {
            c.fn();
        } catch (const vt::Failure& f) {
            error = f.msg;
        } catch (const std::exception& e) {
            error = std::string("uncaught exception: ") + e.what();
        } catch (...) {
            error = "uncaught non-std exception";
        }

        std::cout.rdbuf(oldOut);
        std::cerr.rdbuf(oldErr);

        bool ok = error.empty();
        if (c.kind == vt::Kind::Normal) {
            if (ok) {
                std::printf("PASS   %s\n", c.name.c_str());
                pass++;
            } else {
                std::printf("FAIL   %s\n       %s\n", c.name.c_str(), error.c_str());
                if (!captured.str().empty())
                    std::printf("       --- captured output ---\n%s\n", captured.str().c_str());
                failures.push_back(c.name);
                fail++;
            }
        } else {
            if (ok) {
                std::printf("XPASS  %-48s bug appears FIXED -> change KNOWN_BUG to TEST\n", c.name.c_str());
                xpasses.push_back(c.name);
                xpass++;
            } else {
                std::printf("XFAIL  %-48s %s\n", c.name.c_str(), c.note.c_str());
                xfail++;
            }
        }
    }

    std::printf("\n%d passed, %d failed, %d known bugs (xfail), %d unexpectedly passing (xpass), %d known crashes skipped\n",
                pass, fail, xfail, xpass, skipped);
    for (auto& f : failures) std::printf("  FAILED: %s\n", f.c_str());
    for (auto& f : xpasses) std::printf("  XPASS:  %s\n", f.c_str());

    return (fail || xpass) ? 1 : 0;
}
