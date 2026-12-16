#include "document_db.h"

#include "logger.h"

#include <algorithm>

DocumentDB::DocumentDB(StorageManager *storage)
    : hnsw(16, 200),
      storage(storage)
{
}

void DocumentDB::loadFromStorage()
{
    std::lock_guard<std::mutex> lk(mu);

    if (!storage)
        return;

    std::vector<StoredDocument> documents =
        storage->loadDocuments();

    for (const auto &document : documents)
    {
        if (dims == 0)
            dims = static_cast<int>(document.emb.size());

        // Mixed sizes (e.g. after switching embedding model) would make the
        // distance functions read past the end of the shorter vector.
        if (static_cast<int>(document.emb.size()) != dims)
        {
            LOG_WARN("DocumentDB", "skipping stored document " << document.id << ": " << document.emb.size() << " dims, expected " << dims);
            continue;
        }

        DocItem item{
            document.id,
            document.title,
            document.text,
            document.emb,
            "",
            "",
            ""};

        store[item.id] = item;

        VectorItem vi{
            item.id,
            item.title,
            "doc",
            item.emb};

        hnsw.insert(vi, cosine);
        bf.insert(vi);

        if (item.id >= nextId)
            nextId = item.id + 1;
    }

    // Rows skipped above still own their ids: never hand those out again.
    nextId = std::max(nextId, storage->maxDocumentId() + 1);
}

int DocumentDB::insert(const std::string &title,
                       const std::string &text,
                       const std::vector<float> &emb)
{
    std::vector<int> ids;
    if (!insertBatch({NewChunk{title, text, emb}}, ids))
        return -1;
    return ids[0];
}

bool DocumentDB::insertBatch(const std::vector<NewChunk> &chunks, std::vector<int> &ids)
{
    std::lock_guard<std::mutex> lk(mu);
    ids.clear();

    if (chunks.empty())
        return false;

    // All chunks must share one embedding size. An empty store accepts any
    // size, so the embedding model can change once old documents are deleted.
    const size_t size = chunks[0].emb.size();
    if (size == 0 || (!store.empty() && static_cast<int>(size) != dims))
        return false;
    for (const auto &c : chunks)
        if (c.emb.size() != size)
            return false;

    // Persist first, all chunks in one transaction: either every chunk is on
    // disk or none is, and memory is only touched after COMMIT succeeds.
    // (HNSW::remove does not repair the graph, so undoing memory is lossy.)
    if (storage)
    {
        StorageManager::Transaction tx(*storage);
        if (!tx.active())
            return false;

        for (size_t i = 0; i < chunks.size(); i++)
        {
            StoredDocument document{nextId + static_cast<int>(i), chunks[i].title,
                                    chunks[i].text, chunks[i].emb};
            if (!storage->saveDocument(document))
                return false;   // ~Transaction rolls back
        }

        if (!tx.commit())
            return false;
    }

    dims = static_cast<int>(size);

    for (const auto &c : chunks)
    {
        const int id = nextId++;
        store[id] = DocItem{id, c.title, c.text, c.emb, "", "", ""};

        VectorItem vi{id, c.title, "doc", c.emb};
        hnsw.insert(vi, cosine);
        bf.insert(vi);

        ids.push_back(id);
    }

    return true;
}

std::vector<std::pair<float, DocItem>> DocumentDB::search(
    const std::vector<float> &q,
    int k,
    float max_dist)
{
    std::lock_guard<std::mutex> lk(mu);

    if (store.empty() || static_cast<int>(q.size()) != dims)
        return {};

    auto raw = (store.size() < 10)
                   ? bf.knn(q, k, cosine)
                   : hnsw.knn(q, k, 50, cosine);

    std::vector<std::pair<float, DocItem>> out;

    for (auto &[d, id] : raw)
    {
        if (store.count(id) && d <= max_dist)
            out.push_back({d, store[id]});
    }

    return out;
}

bool DocumentDB::remove(int id)
{
    std::lock_guard<std::mutex> lk(mu);

    if (!store.count(id))
        return false;

    if (storage)
    {
        if (!storage->deleteDocument(id))
            return false;
    }

    store.erase(id);

    hnsw.remove(id);
    bf.remove(id);

    return true;
}

std::vector<DocItem> DocumentDB::all()
{
    std::lock_guard<std::mutex> lk(mu);

    std::vector<DocItem> r;

    for (auto &[id, v] : store)
        r.push_back(v);

    return r;
}

bool DocumentDB::contains(int id)
{
    std::lock_guard<std::mutex> lk(mu);

    return store.count(id) > 0;
}

size_t DocumentDB::size()
{
    std::lock_guard<std::mutex> lk(mu);

    return store.size();
}

int DocumentDB::getDims()
{
    std::lock_guard<std::mutex> lk(mu);

    return dims;
}