#pragma once
// Metric helpers for the RAG evaluation harness (eval/rag_eval.cpp).
// Header-only and free of I/O so tests/test_eval.cpp can check them.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>

namespace rageval {

inline std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Case-insensitive substring test.
inline bool containsCI(const std::string& haystack, const std::string& needle) {
    return lower(haystack).find(lower(needle)) != std::string::npos;
}

// An expected-answer term: alternatives separated by '|', any one suffices.
inline bool termMatches(const std::string& answer, const std::string& term) {
    size_t start = 0;
    while (true) {
        size_t bar = term.find('|', start);
        std::string alt = term.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
        if (!alt.empty() && containsCI(answer, alt)) return true;
        if (bar == std::string::npos) return false;
        start = bar + 1;
    }
}

// True if every term matches (no terms: true) and no reject term does.
// Reject terms catch answers that contradict the document while still
// mentioning its words ("36 to 38 ATP, not 30 to 32 as the context says").
inline bool answerMatches(const std::string& answer, const std::vector<std::string>& terms,
                          const std::vector<std::string>& reject = {}) {
    for (const auto& t : terms)
        if (!termMatches(answer, t)) return false;
    for (const auto& t : reject)
        if (termMatches(answer, t)) return false;
    return true;
}

// True if the answer says the information is not available, e.g. "the
// documents do not mention ...". Used for questions whose relevant document
// lacks the answer: saying so is right, inventing an answer is wrong.
inline bool abstains(const std::string& answer) {
    static const char* const phrases[] = {
        "not mention", "n't mention", "not specif", "n't specif", "not say", "n't say",
        "not state", "n't state", "not provide", "n't provide", "not include", "n't include",
        "not contain", "n't contain", "not cover", "n't cover", "not given", "not listed",
        "no information", "no mention", "no details", "not available", "not known",
        "don't know", "do not know", "unknown", "not found", "not in the",
        "n't have information", "n't have enough information", "n't have any information",
        "n't have specific", "n't have details", "n't find", "not find", "unable to find",
        "not able to find",
    };
    std::string a = lower(answer);
    for (size_t i = 0; i < a.size(); i++)   // curly apostrophe -> '
        if (static_cast<unsigned char>(a[i]) == 0xE2 && i + 2 < a.size() &&
            static_cast<unsigned char>(a[i + 1]) == 0x80 && static_cast<unsigned char>(a[i + 2]) == 0x99)
            a.replace(i, 3, "'");
    for (const char* p : phrases)
        if (a.find(p) != std::string::npos) return true;
    return false;
}

// Whitespace-separated words.
inline int wordCount(const std::string& s) {
    int n = 0;
    bool in = false;
    for (unsigned char c : s) {
        bool sp = std::isspace(c) != 0;
        if (!sp && !in) n++;
        in = !sp;
    }
    return n;
}

// `s` with each run of whitespace turned into one space, trimmed (chunkers
// may change line breaks and spacing).
inline std::string collapseSpace(const std::string& s) {
    std::string out;
    bool space = false;
    for (unsigned char c : s) {
        if (std::isspace(c)) { space = !out.empty(); continue; }
        if (space) { out += ' '; space = false; }
        out += static_cast<char>(c);
    }
    return out;
}

// Same text ignoring case and whitespace differences.
inline bool sameText(const std::string& a, const std::string& b) {
    return lower(collapseSpace(a)) == lower(collapseSpace(b));
}

// 1/rank of the first relevant result (ranks start at 1), or 0 if none.
inline double reciprocalRank(const std::vector<bool>& relevantByRank) {
    for (size_t i = 0; i < relevantByRank.size(); i++)
        if (relevantByRank[i]) return 1.0 / static_cast<double>(i + 1);
    return 0.0;
}

// Fraction of results that are relevant; 0 for an empty list.
inline double precision(const std::vector<bool>& relevantByRank) {
    if (relevantByRank.empty()) return 0.0;
    size_t n = std::count(relevantByRank.begin(), relevantByRank.end(), true);
    return static_cast<double>(n) / static_cast<double>(relevantByRank.size());
}

// |found ∩ truth| / |truth|; 1 when truth is empty (nothing to find).
inline double overlapRecall(const std::vector<int>& found, const std::vector<int>& truth) {
    if (truth.empty()) return 1.0;
    size_t hit = 0;
    for (int t : truth)
        if (std::find(found.begin(), found.end(), t) != found.end()) hit++;
    return static_cast<double>(hit) / static_cast<double>(truth.size());
}

struct Stats {
    size_t n = 0;
    double mean = 0, min = 0, p50 = 0, p95 = 0, max = 0;
};

// Percentiles use the nearest-rank method: the smallest value with at least
// p% of the samples at or below it.
inline Stats summarize(std::vector<double> v) {
    Stats s;
    s.n = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    auto rank = [&](double p) {
        size_t r = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(v.size())));
        return v[std::min(std::max<size_t>(r, 1), v.size()) - 1];
    };
    s.mean = sum / static_cast<double>(v.size());
    s.min = v.front();
    s.max = v.back();
    s.p50 = rank(50);
    s.p95 = rank(95);
    return s;
}

} // namespace rageval
