#include "chunker.h"
#include "ollama_client.h"
#include "json_utils.h"
#include "httplib.h"
#include "document_db.h"
#include "vector_item.h"
#include "bruteforce.h"
#include "kdtree.h"
#include "hnsw.h"
#include "vector_db.h"
#include "demo_data.h"
#include "demo_routes.h"
#include "document_routes.h"
#include "server_routes.h"
#include "storage_manager.h"
#include "logger.h"
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <queue>
#include <set>
#include <sstream>
#include <iomanip>
#include <functional>
#include <fstream>
#include <climits>

static const int DIMS = 16;   // demo vectors
// Doc embeddings dimension is determined at runtime from Ollama's model output

// =====================================================================
//  DATA TYPES
// =====================================================================




// =====================================================================
//  DISTANCE METRICS
// =====================================================================


// =====================================================================
//  BRUTE FORCE
// =====================================================================


// =====================================================================
//  KD-TREE
// =====================================================================



// =====================================================================
//  HNSW — Hierarchical Navigable Small World
// =====================================================================



// =====================================================================
//  VECTOR DATABASE  (demo 16D index)
// =====================================================================

// =====================================================================
//  JSON HELPERS
// =====================================================================

// =====================================================================
//  TEXT CHUNKER
// =====================================================================

// =====================================================================
//  OLLAMA CLIENT  — wraps local Ollama REST API
//  Install:  https://ollama.com
//  Models:   ollama pull nomic-embed-text
//            ollama pull llama3.2
// =====================================================================

// =====================================================================
//  DOCUMENT DATABASE  — HNSW over real Ollama embeddings
// =====================================================================

// =====================================================================
//  DEMO DATA  (16D categorical vectors)
// =====================================================================

// =====================================================================
//  HTTP SERVER
// =====================================================================

int main() {
    if (!logger::configureFromEnv())
        LOG_WARN("Main", "ignoring invalid VF_LOG_LEVEL (use debug, info, warn, error or off)");

    StorageManager storage;

    if (!storage.open("data/vectorforge.db")) {
        return 1;
    }

    if (!storage.initializeSchema()) {
        return 1;
    }

    VectorDB db(DIMS, &storage);

    //-------------------

    DocumentDB docDB(&storage);
    OllamaClient ollama;

    
    db.loadFromStorage(); //temporary change to load from storage instead of demo data.
    docDB.loadFromStorage(); // Load documents from storage

    // Check Ollama at startup (non-fatal)
    bool ollamaUp = ollama.isAvailable();
    LOG_INFO("Main", "=== VectorForge === http://localhost:8080");
    LOG_INFO("Main", "restored " << db.size() << " vectors (" << DIMS << " dims) and "
                     << docDB.documentCount() << " documents (" << docDB.size()
                     << " chunks) | HNSW + KD-Tree + BruteForce");
    ChunkConfig chunking = chunkConfigFromEnv();
    LOG_INFO("Main", "chunking: " << chunking.words << " words, " << chunking.overlap << " overlap, "
                     << chunkStrategyName(chunking.strategy) << " strategy");
    RetrievalConfig retrieval = retrievalConfigFromEnv();
    LOG_INFO("Main", "retrieval: top " << retrieval.k << " chunks, max cosine distance " << retrieval.maxDistance
                     << ", max " << retrieval.maxContextWords << " context words");
    if (ollamaUp)
        LOG_INFO("Main", "Ollama ONLINE | embed model: " << ollama.embedModel
                         << " | gen model: " << ollama.genModel);
    else
        LOG_WARN("Main", "Ollama OFFLINE: document features unavailable (install from ollama.com, run 'ollama serve')");

    httplib::Server svr;

    registerDemoRoutes(svr, db, DIMS);

    registerDocumentRoutes(
    svr,
    docDB,
    ollama,
    chunking,
    retrieval
    );

    registerServerRoutes(
    svr,
    db,
    docDB,
    ollama,
    DIMS,
    &storage
);

    // ── DEMO VECTOR ENDPOINTS ─────────────────────────────────────────

    // ── DOCUMENT + RAG ENDPOINTS ──────────────────────────────────────

    if (!svr.listen("0.0.0.0", 8080)) {
        LOG_ERROR("Main", "could not listen on port 8080 (already in use?)");
        storage.close();
        return 1;
    }

    storage.close();

    return 0;
}
