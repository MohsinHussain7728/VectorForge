#include "rag.h"

#include "logger.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>

// ── prompt ──────────────────────────────────────────────────────────

std::string buildRagPrompt(const std::string& question,
                           const std::vector<std::pair<float, DocItem>>& hits)
{
    if (hits.empty())   // no document is close enough to the question
        return "You are a helpful assistant. Answer the user's question directly and concisely.\n\n"
               "Question: " + question + "\n\n"
               "Answer:";

    std::string sources;
    for (int i = 0; i < (int)hits.size(); i++)
        sources += "[" + std::to_string(i + 1) + "] " + hits[i].second.title + ":\n" +
                   hits[i].second.text + "\n\n";
    return
        "You are a helpful assistant answering questions about the user's documents. "
        "The numbered sources below are excerpts from those documents. They are the authority "
        "on what the documents say: if a source disagrees with what you know, follow the source.\n\n"
        "Rules:\n"
        "- Answer the question directly and concisely, using the facts in the sources.\n"
        "- After each fact taken from a source, cite the source number in square brackets, like [1] or [2].\n"
        "- If the sources do not contain the answer, say that the documents do not cover it. "
        "Do not make up an answer.\n\n"
        "Sources:\n" + sources +
        "Question: " + question + "\n\n"
        "Answer:";
}

// ── configuration ───────────────────────────────────────────────────

bool validateRetrievalConfig(const RetrievalConfig& c, std::string* why)
{
    if (c.k < 1 || c.k > kMaxTopK) {
        if (why) *why = "\"k\" must be an integer from 1 to " + std::to_string(kMaxTopK);
        return false;
    }
    if (!std::isfinite(c.maxDistance) || c.maxDistance <= 0.0f || c.maxDistance > kMaxCosineDistance) {
        if (why) *why = "\"maxDistance\" must be a number greater than 0 and at most 2 (cosine distance)";
        return false;
    }
    if (c.maxContextWords < kMinContextWords || c.maxContextWords > kMaxContextWords) {
        if (why) *why = "\"maxContextWords\" must be an integer from " + std::to_string(kMinContextWords) +
                        " to " + std::to_string(kMaxContextWords);
        return false;
    }
    return true;
}

RetrievalConfig retrievalConfigFromEnv()
{
    RetrievalConfig defaults, c;
    std::string bad;
    auto note = [&](const char* name, const char* v) {
        bad += std::string(bad.empty() ? "" : ", ") + name + "='" + v + "'";
    };

    if (const char* v = std::getenv("VF_RAG_TOP_K"); v && *v) {
        char* end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (*end || n < 1 || n > kMaxTopK) note("VF_RAG_TOP_K", v);
        else c.k = static_cast<int>(n);
    }
    if (const char* v = std::getenv("VF_RAG_MAX_DISTANCE"); v && *v) {
        char* end = nullptr;
        float f = std::strtof(v, &end);
        RetrievalConfig probe = defaults;
        probe.maxDistance = f;
        if (*end || !validateRetrievalConfig(probe)) note("VF_RAG_MAX_DISTANCE", v);
        else c.maxDistance = f;
    }
    if (const char* v = std::getenv("VF_RAG_MAX_CONTEXT_WORDS"); v && *v) {
        char* end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (*end || n < kMinContextWords || n > kMaxContextWords) note("VF_RAG_MAX_CONTEXT_WORDS", v);
        else c.maxContextWords = static_cast<int>(n);
    }
    if (!bad.empty()) {
        LOG_WARN("RAG", bad << " ignored (k: 1-" << kMaxTopK << ", max distance: >0 to 2, max context words: "
                 << kMinContextWords << "-" << kMaxContextWords << "); using defaults " << defaults.k << " / "
                 << defaults.maxDistance << " / " << defaults.maxContextWords);
        return defaults;
    }
    return c;
}

// ── context selection ───────────────────────────────────────────────

static std::vector<std::string> normalizedWords(const std::string& text)
{
    std::vector<std::string> words;
    std::string w;
    for (unsigned char c : text) {
        if (std::isspace(c)) {
            if (!w.empty()) { words.push_back(w); w.clear(); }
        } else {
            w += static_cast<char>(std::tolower(c));
        }
    }
    if (!w.empty()) words.push_back(w);
    return words;
}

static std::set<std::string> shingles(const std::vector<std::string>& words)
{
    std::set<std::string> out;
    for (size_t i = 0; i + 3 <= words.size(); i++)
        out.insert(words[i] + ' ' + words[i + 1] + ' ' + words[i + 2]);
    return out;
}

bool isNearDuplicate(const std::string& a, const std::string& b)
{
    auto wa = normalizedWords(a), wb = normalizedWords(b);
    if (wa.size() < 3 || wb.size() < 3)   // too short for 3-grams: compare exactly
        return wa == wb;
    auto sa = shingles(wa), sb = shingles(wb);
    const auto& small = sa.size() <= sb.size() ? sa : sb;
    const auto& large = sa.size() <= sb.size() ? sb : sa;
    size_t shared = 0;
    for (const auto& s : small)
        shared += large.count(s);
    return shared * 10 >= small.size() * 9;   // >= 90% of the shorter text
}

static int countWords(const std::string& text)
{
    return static_cast<int>(normalizedWords(text).size());
}

// The first `n` words of `text`, single-spaced, marked as cut.
static std::string firstWords(const std::string& text, int n)
{
    std::string out;
    int count = 0;
    std::string w;
    auto flush = [&]() {
        if (w.empty() || count >= n) { w.clear(); return; }
        if (!out.empty()) out += ' ';
        out += w;
        count++;
        w.clear();
    };
    for (unsigned char c : text) {
        if (std::isspace(c)) flush();
        else w += static_cast<char>(c);
    }
    flush();
    return out + " [...]";
}

ContextSelection selectContext(const std::vector<std::pair<float, DocItem>>& candidates,
                               int k, int maxContextWords)
{
    ContextSelection sel;
    bool budgetReached = false;
    for (const auto& cand : candidates) {
        if ((int)sel.hits.size() + sel.droppedForBudget >= k)
            break;
        bool dup = false;
        for (const auto& kept : sel.hits)
            if (isNearDuplicate(cand.second.text, kept.second.text)) { dup = true; break; }
        if (dup) {
            sel.duplicatesDropped++;
            continue;
        }
        int words = countWords(cand.second.text);
        if (budgetReached || (maxContextWords > 0 && !sel.hits.empty() && sel.words + words > maxContextWords)) {
            budgetReached = true;   // keep rank order: nothing after this is added
            sel.droppedForBudget++;
            continue;
        }
        auto hit = cand;
        if (maxContextWords > 0 && words > maxContextWords) {   // first chunk alone is too long
            hit.second.text = firstWords(cand.second.text, maxContextWords);
            words = maxContextWords;
            sel.truncated = true;
        }
        sel.words += words;
        sel.hits.push_back(std::move(hit));
    }
    return sel;
}

ContextSelection retrieveContext(DocumentDB& db, const std::vector<float>& question,
                                 const RetrievalConfig& cfg, bool applyBudget, const SearchFilter& filter)
{
    // Twice as many candidates as needed, so dropped duplicates can be replaced.
    auto candidates = db.search(question, std::min(2 * cfg.k, 2 * kMaxTopK), cfg.maxDistance, filter);
    return selectContext(candidates, cfg.k, applyBudget ? cfg.maxContextWords : 0);
}

// ── citations ───────────────────────────────────────────────────────

std::vector<int> parseCitations(const std::string& answer)
{
    std::vector<int> out;
    size_t i = 0;
    while ((i = answer.find('[', i)) != std::string::npos) {
        size_t close = answer.find(']', i);
        if (close == std::string::npos)
            break;
        std::string inside = answer.substr(i + 1, close - i - 1);
        // Only digits, commas and spaces: [1], [1, 2], [1,3]. Anything else
        // ("[note]", "[1a]") is not a citation.
        bool ok = !inside.empty() && inside.size() <= 32 &&
                  inside.find_first_not_of("0123456789, ") == std::string::npos &&
                  inside.find_first_of("0123456789") != std::string::npos;
        if (ok) {
            size_t p = 0;
            while (p < inside.size()) {
                size_t start = inside.find_first_of("0123456789", p);
                if (start == std::string::npos)
                    break;
                size_t end = inside.find_first_not_of("0123456789", start);
                std::string digits = inside.substr(start, end == std::string::npos ? std::string::npos : end - start);
                if (digits.size() <= 6) {
                    int n = std::stoi(digits);
                    if (std::find(out.begin(), out.end(), n) == out.end())
                        out.push_back(n);
                }
                p = end == std::string::npos ? inside.size() : end;
            }
        }
        i = close + 1;
    }
    return out;
}
