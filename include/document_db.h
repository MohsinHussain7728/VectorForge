#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>

#include "hnsw.h"
#include "bruteforce.h"
#include "vector_item.h"
#include "distance_utils.h"
#include "storage_manager.h"

struct VectorItem;

// =====================================================================
// DOCUMENT ITEM
// =====================================================================

// One stored chunk with its document metadata (id, title, text, emb,
// docId, docTitle, chunkIndex, chunkCount, sourceType, originalFile,
// createdAt). Same layout in memory and in SQLite.
using DocItem = StoredDocument;

// Restricts a search to chunks of matching documents. Each non-empty list
// must match (a chunk's docId in docIds AND its sourceType in sourceTypes);
// an empty list does not restrict.
struct SearchFilter {
    std::vector<int> docIds;
    std::vector<std::string> sourceTypes;
    bool empty() const { return docIds.empty() && sourceTypes.empty(); }
    bool matches(const DocItem& d) const;
};


// =====================================================================
// DOCUMENT DATABASE
// =====================================================================


class DocumentDB {
    std::unordered_map<int, DocItem> store;
    HNSW hnsw;
    BruteForce bf;       // brute force fallback for small sets

    std::mutex mu;
    StorageManager* storage;
    int nextId = 1;
    int dims   = 0;      // determined from first inserted embedding

public:
    explicit DocumentDB(StorageManager* storage = nullptr);

    // Insert one chunk with its pre-computed embedding; returns its id, or -1.
    int insert(
        const std::string& title,
        const std::string& text,
        const std::vector<float>& emb
    );

    struct NewChunk {
        std::string title;
        std::string text;
        std::vector<float> emb;
    };

    // Metadata shared by every chunk of one inserted document.
    struct DocMeta {
        std::string title;                 // "" = first chunk's title
        std::string sourceType;            // "" = "text"
        std::string originalFile;
    };

    // Inserts the chunks of one document atomically (one SQLite transaction):
    // on success `ids` holds their ids in order and the document's docId is
    // ids[0]; on failure nothing is stored, in SQLite or in memory, and no id
    // is used up.
    bool insertBatch(const std::vector<NewChunk>& chunks, std::vector<int>& ids,
                     const DocMeta& meta = DocMeta());

    // Semantic search: the k most similar chunks within max_dist, nearest
    // first. With a filter, only matching chunks are considered, ranked by an
    // exact scan (the index cannot skip non-matching chunks).
    std::vector<std::pair<float, DocItem>> search(
        const std::vector<float>& q,
        int k,
        float max_dist = 0.7f,
        const SearchFilter& filter = SearchFilter()
    );

    // true if at least one chunk of document `docId` is stored.
    bool hasDocument(int docId);

    // false if the id does not exist or SQLite failed; use contains() to tell them apart.
    bool remove(int id);

    struct RemoveReport {
        std::vector<int> removed;          // chunk ids, ascending
        std::vector<int> missingIds;       // requested chunk ids that do not exist
        std::vector<int> missingDocIds;    // requested documents with no chunks
        bool storageFailed = false;
        bool ok() const { return !storageFailed && missingIds.empty() && missingDocIds.empty(); }
    };

    // Removes the given chunks plus every chunk of the given documents, all
    // or nothing: if anything requested is missing or SQLite fails, nothing
    // is removed (one transaction).
    RemoveReport removeBatch(const std::vector<int>& ids, const std::vector<int>& docIds);

    bool contains(int id);

    // All chunks, ordered by id.
    std::vector<DocItem> all();

    struct DocSummary {
        int docId;
        std::string title, sourceType, originalFile, createdAt;
        std::vector<int> chunkIds;         // chunks still stored, ascending
        int chunkCount;                    // chunks the document was inserted with
    };

    // One entry per document, ordered by docId.
    std::vector<DocSummary> documents();

    size_t size();                         // number of chunks
    size_t documentCount();

    int getDims();

    void loadFromStorage();
};
