#pragma once

#include <mutex>
#include <vector>
#include <string>
#include "vector_item.h"
#include <sqlite3.h>

// One chunk of a document. Chunks inserted together form one document,
// identified by docId (the id of its first chunk).
struct StoredDocument
{
    int id;
    std::string title;          // chunk title, e.g. "Networking [2/3]"
    std::string text;
    std::vector<float> emb;

    // Metadata. Rows written before these columns existed get values derived
    // from the "title [i/n]" naming when loaded (see loadDocuments()).
    int docId = 0;              // 0 when saving: use id
    std::string docTitle;       // document title without the " [i/n]" suffix
    int chunkIndex = 1;         // 1-based
    int chunkCount = 1;
    std::string sourceType;     // e.g. "text", "md", "pdf"
    std::string originalFile;   // uploaded file name, if any
    std::string createdAt;      // ISO-8601 UTC; "" for legacy rows
};

struct StorageHealth
{
    bool ok = false;
    std::string journalMode;
    long long vectorRows = 0;
    long long documentRows = 0;
    std::string error;          // set when !ok
};


// Owns the single SQLite connection shared by VectorDB and DocumentDB.
//
// Thread safety: every method locks one recursive mutex. A Transaction holds
// that same lock for its whole lifetime, so no other thread's write can slip
// into (and be rolled back with) someone else's transaction.
class StorageManager {
private:
    sqlite3* db;
    std::recursive_mutex mu;

    std::string serializeEmbedding(const std::vector<float>& embedding);
    std::vector<float> deserializeEmbedding(const std::string& embeddingStr);

    bool exec(const char* sql);
    int maxId(const char* table);

public:
    StorageManager();
    ~StorageManager();

    bool open(const std::string& dbPath);
    void close();

    // Creates missing tables and adds columns introduced after a database
    // was created (the documents metadata columns), so old files keep working.
    bool initializeSchema();

    // Runs a real query against both tables; never throws.
    StorageHealth health();

    // Inserts fail (instead of overwriting) if the id already exists.
    bool saveVector(const VectorItem& item);
    std::vector<VectorItem> loadVectors();
    bool deleteVector(int id);

    bool saveDocument(const StoredDocument& document);
    std::vector<StoredDocument> loadDocuments();
    bool deleteDocument(int id);

    // Highest id in the table (0 if empty), counting rows that loadVectors()/
    // loadDocuments() skipped, so new ids never collide with them.
    int maxVectorId();
    int maxDocumentId();

    // RAII transaction:
    //
    //   StorageManager::Transaction tx(storage);
    //   if (!tx.active()) ...fail...
    //   ...saveDocument(...) calls...
    //   if (!tx.commit()) ...fail (already rolled back)...
    //
    // Destroyed without commit() -> rolled back.
    class Transaction {
    public:
        explicit Transaction(StorageManager& sm);
        ~Transaction();
        Transaction(const Transaction&) = delete;
        Transaction& operator=(const Transaction&) = delete;

        bool active() const { return state == State::Open; }
        bool commit();     // false if COMMIT failed; the transaction is then rolled back
        void rollback();

    private:
        enum class State { Failed, Open, Done };
        StorageManager& sm;
        std::unique_lock<std::recursive_mutex> lock;
        State state = State::Failed;
    };
};
