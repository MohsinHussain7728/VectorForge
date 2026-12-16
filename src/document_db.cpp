#include "document_db.h"

#include "logger.h"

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
}

int DocumentDB::insert(const std::string &title,
                       const std::string &text,
                       const std::vector<float> &emb)
{
    std::lock_guard<std::mutex> lk(mu);

    // All chunks must share one embedding size. An empty store accepts any
    // size, so the embedding model can change once old documents are deleted.
    if (emb.empty() || (!store.empty() && static_cast<int>(emb.size()) != dims))
        return -1;

    const int id = nextId;

    // Persist first: if SQLite fails, nothing in memory has changed.
    // (HNSW::remove does not repair the graph, so rolling back is lossy.)
    if (storage)
    {
        StoredDocument document{id, title, text, emb};

        if (!storage->saveDocument(document))
            return -1;
    }

    nextId++;

    dims = static_cast<int>(emb.size());

    store[id] = DocItem{id, title, text, emb, "", "", ""};

    VectorItem vi{id, title, "doc", emb};

    hnsw.insert(vi, cosine);
    bf.insert(vi);

    return id;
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