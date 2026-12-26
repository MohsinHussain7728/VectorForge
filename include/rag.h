#pragma once

#include "document_db.h"

#include <string>
#include <utility>
#include <vector>

// The prompt /doc/ask sends to the LLM for `question` and the retrieved
// chunks (distance, chunk), best first. Shared with the RAG evaluation
// harness (eval/) so it measures exactly what the server does.
std::string buildRagPrompt(const std::string& question,
                           const std::vector<std::pair<float, DocItem>>& hits);
