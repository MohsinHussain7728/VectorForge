#pragma once

#include "document_db.h"

#include <string>
#include <utility>
#include <vector>

// How many chunks /doc/search and /doc/ask retrieve, and how far (cosine
// distance, 0 = identical, 2 = opposite) a chunk may be from the question.
//
// maxDistance 0.5 was chosen with eval/ (Sprint 5 Task 2): on the benchmark
// it keeps every chunk 0.7 found while dropping all off-topic context, with
// 250/30, 120/20 and 60/10 chunking (eval/results/sweep-250-30.json).
struct RetrievalConfig {
    int k = 3;
    float maxDistance = 0.5f;
};

constexpr int kMaxTopK = 50;
constexpr float kMaxCosineDistance = 2.0f;

// k from 1 to kMaxTopK; maxDistance in (0, 2].
bool validateRetrievalConfig(const RetrievalConfig& c, std::string* why = nullptr);

// Defaults from VF_RAG_TOP_K and VF_RAG_MAX_DISTANCE; unset or invalid
// values keep the built-in defaults (invalid ones are logged).
RetrievalConfig retrievalConfigFromEnv();

// The prompt /doc/ask sends to the LLM for `question` and the retrieved
// chunks (distance, chunk), best first. Shared with the RAG evaluation
// harness (eval/) so it measures exactly what the server does.
std::string buildRagPrompt(const std::string& question,
                           const std::vector<std::pair<float, DocItem>>& hits);
