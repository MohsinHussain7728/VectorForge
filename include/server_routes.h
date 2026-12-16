#pragma once

#include "httplib.h"
#include "vector_db.h"
#include "document_db.h"
#include "ollama_client.h"
#include "storage_manager.h"

void registerServerRoutes(
    httplib::Server& svr,
    VectorDB& db,
    DocumentDB& docDB,
    OllamaClient& ollama,
    int dims,
    StorageManager* storage = nullptr   // for /health and /health/db
);