#pragma once

#include "httplib.h"
#include "chunker.h"
#include "document_db.h"
#include "ollama_client.h"
#include "rag.h"

// chunkDefaults: chunk size/overlap for /doc/insert requests that do not set
// "chunkWords"/"overlapWords" (main passes chunkConfigFromEnv()).
// retrievalDefaults: k and maxDistance for /doc/search and /doc/ask requests
// that do not set them (main passes retrievalConfigFromEnv()).
void registerDocumentRoutes(
    httplib::Server& svr,
    DocumentDB& docDB,
    OllamaClient& ollama,
    const ChunkConfig& chunkDefaults = ChunkConfig(),
    const RetrievalConfig& retrievalDefaults = RetrievalConfig()
);