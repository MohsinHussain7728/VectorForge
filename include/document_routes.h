#pragma once

#include "httplib.h"
#include "chunker.h"
#include "document_db.h"
#include "ollama_client.h"

// chunkDefaults: chunk size/overlap for /doc/insert requests that do not set
// "chunkWords"/"overlapWords" (main passes chunkConfigFromEnv()).
void registerDocumentRoutes(
    httplib::Server& svr,
    DocumentDB& docDB,
    OllamaClient& ollama,
    const ChunkConfig& chunkDefaults = ChunkConfig()
);