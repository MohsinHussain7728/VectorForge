#include "rag.h"

#include "logger.h"

#include <cmath>
#include <cstdlib>

std::string buildRagPrompt(const std::string& question,
                           const std::vector<std::pair<float, DocItem>>& hits)
{
    std::string ctx;
    for (int i = 0; i < (int)hits.size(); i++)
        ctx += "[" + std::to_string(i + 1) + "] " + hits[i].second.title + ":\n" +
               hits[i].second.text + "\n\n";
    return
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
        "Just answer the question naturally.\n\n"
        "Context:\n" + ctx +
        "Question: " + question + "\n\n"
        "Answer:";
}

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
    return true;
}

RetrievalConfig retrievalConfigFromEnv()
{
    RetrievalConfig defaults, c;
    std::string bad;

    if (const char* v = std::getenv("VF_RAG_TOP_K"); v && *v) {
        char* end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (*end || n < 1 || n > kMaxTopK)
            bad = std::string("VF_RAG_TOP_K='") + v + "'";
        else
            c.k = static_cast<int>(n);
    }
    if (const char* v = std::getenv("VF_RAG_MAX_DISTANCE"); v && *v) {
        char* end = nullptr;
        float f = std::strtof(v, &end);
        RetrievalConfig probe = c;
        probe.maxDistance = f;
        if (*end || !validateRetrievalConfig(probe))
            bad += std::string(bad.empty() ? "" : ", ") + "VF_RAG_MAX_DISTANCE='" + v + "'";
        else
            c.maxDistance = f;
    }
    if (!bad.empty()) {
        LOG_WARN("RAG", bad << " ignored (k: 1-" << kMaxTopK << ", max distance: >0 to 2); using defaults "
                 << defaults.k << " / " << defaults.maxDistance);
        return defaults;
    }
    return c;
}
