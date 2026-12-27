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
//
// maxContextWords caps the chunk text put into the /doc/ask prompt. Ollama
// runs llama3.2 with a 4096-token window and silently drops the start of a
// longer prompt (the instructions); 1500 words is about 2000 tokens, leaving
// room for the instructions and the answer.
struct RetrievalConfig {
    int k = 3;
    float maxDistance = 0.5f;
    int maxContextWords = 1500;
};

constexpr int kMaxTopK = 50;
constexpr float kMaxCosineDistance = 2.0f;
constexpr int kMinContextWords = 100;
constexpr int kMaxContextWords = 20000;   // only sensible with a larger Ollama num_ctx

// k from 1 to kMaxTopK; maxDistance in (0, 2]; maxContextWords from
// kMinContextWords to kMaxContextWords.
bool validateRetrievalConfig(const RetrievalConfig& c, std::string* why = nullptr);

// Defaults from VF_RAG_TOP_K, VF_RAG_MAX_DISTANCE and
// VF_RAG_MAX_CONTEXT_WORDS; if any is invalid, all built-in defaults are
// used (and the problem is logged).
RetrievalConfig retrievalConfigFromEnv();

// The chunks chosen as context for a question, best first.
struct ContextSelection {
    std::vector<std::pair<float, DocItem>> hits;
    int duplicatesDropped = 0;   // candidates repeating an already chosen chunk
    int droppedForBudget = 0;    // chunks left out to stay within maxContextWords
    bool truncated = false;      // the first chunk alone exceeded the budget and was cut
    int words = 0;               // words of chunk text in `hits`
};

// True if most of `a`'s or `b`'s word 3-grams also occur in the other
// (>= 90% of the shorter text's), ignoring case and whitespace: exact copies,
// a document uploaded twice, or one chunk contained in another. Neighbouring
// chunks of one document share only their overlap and are not duplicates.
bool isNearDuplicate(const std::string& a, const std::string& b);

// From `candidates` (best first) keeps up to `k` chunks, skipping near
// duplicates of chunks already kept and stopping before the chunk text
// exceeds `maxContextWords` (<= 0: no limit). The first chunk is always kept,
// cut to the budget if needed.
ContextSelection selectContext(const std::vector<std::pair<float, DocItem>>& candidates,
                               int k, int maxContextWords);

// What /doc/search and /doc/ask retrieve: up to 2k candidates within
// cfg.maxDistance, then selectContext(). `applyBudget` is false for
// /doc/search, which returns no chunk text. `filter` limits the search to
// some documents (see SearchFilter).
ContextSelection retrieveContext(DocumentDB& db, const std::vector<float>& question,
                                 const RetrievalConfig& cfg, bool applyBudget,
                                 const SearchFilter& filter = SearchFilter());

// Source numbers cited in an answer as [1], [2, 3] or [1][2], in order of
// first appearance, without repeats. Callers check them against the number
// of sources (a bracketed year such as [2010] is returned too).
std::vector<int> parseCitations(const std::string& answer);

// The prompt /doc/ask sends to the LLM for `question` and the selected
// chunks (distance, chunk), best first, numbered as sources [1], [2], ...
// With no chunks the model answers from general knowledge. Shared with the
// RAG evaluation harness (eval/) so it measures exactly what the server does.
std::string buildRagPrompt(const std::string& question,
                           const std::vector<std::pair<float, DocItem>>& hits);
