#include "document_db.h"

#include "logger.h"

#include <algorithm>
#include <map>
#include <set>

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

        store[document.id] = document;

        VectorItem vi{
            document.id,
            document.title,
            "doc",
            document.emb};

        hnsw.insert(vi, cosine);
        bf.insert(vi);

        if (document.id >= nextId)
            nextId = document.id + 1;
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

bool DocumentDB::insertBatch(const std::vector<NewChunk> &chunks, std::vector<int> &ids,
                             const DocMeta &meta)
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

    // Build the rows (with their future ids) before touching anything.
    const std::string createdAt = logger::utcNow();
    std::vector<DocItem> rows;
    for (size_t i = 0; i < chunks.size(); i++)
    {
        DocItem d;
        d.id = nextId + static_cast<int>(i);
        d.title = chunks[i].title;
        d.text = chunks[i].text;
        d.emb = chunks[i].emb;
        d.docId = nextId;
        d.docTitle = meta.title.empty() ? chunks[0].title : meta.title;
        d.chunkIndex = static_cast<int>(i) + 1;
        d.chunkCount = static_cast<int>(chunks.size());
        d.sourceType = meta.sourceType.empty() ? "text" : meta.sourceType;
        d.originalFile = meta.originalFile;
        d.createdAt = createdAt;
        rows.push_back(std::move(d));
    }

    // Persist first, all chunks in one transaction: either every chunk is on
    // disk or none is, and memory is only touched after COMMIT succeeds.
    // (HNSW::remove does not repair the graph, so undoing memory is lossy.)
    if (storage)
    {
        StorageManager::Transaction tx(*storage);
        if (!tx.active())
            return false;

        for (const auto &row : rows)
            if (!storage->saveDocument(row))
                return false;   // ~Transaction rolls back

        if (!tx.commit())
            return false;
    }

    dims = static_cast<int>(size);
    nextId += static_cast<int>(rows.size());

    for (auto &row : rows)
    {
        VectorItem vi{row.id, row.title, "doc", row.emb};
        hnsw.insert(vi, cosine);
        bf.insert(vi);

        ids.push_back(row.id);
        store[row.id] = std::move(row);
    }

    return true;
}

bool SearchFilter::matches(const DocItem &d) const
{
    if (!docIds.empty() && std::find(docIds.begin(), docIds.end(), d.docId) == docIds.end())
        return false;
    if (!sourceTypes.empty() && std::find(sourceTypes.begin(), sourceTypes.end(), d.sourceType) == sourceTypes.end())
        return false;
    return true;
}

std::vector<std::pair<float, DocItem>> DocumentDB::search(
    const std::vector<float> &q,
    int k,
    float max_dist,
    const SearchFilter &filter)
{
    std::lock_guard<std::mutex> lk(mu);

    if (store.empty() || static_cast<int>(q.size()) != dims || k <= 0)
        return {};

    if (!filter.empty())
    {
        // Exact scan of the matching chunks: post-filtering the index's top k
        // would miss a document whose chunks rank below other documents'.
        std::vector<std::pair<float, int>> scored;
        for (const auto &[id, item] : store)
        {
            if (!filter.matches(item))
                continue;
            float d = cosine(q, item.emb);
            if (d <= max_dist)
                scored.push_back({d, id});
        }
        size_t n = std::min(scored.size(), static_cast<size_t>(k));
        std::partial_sort(scored.begin(), scored.begin() + n, scored.end());   // ties: lower id first
        std::vector<std::pair<float, DocItem>> out;
        for (size_t i = 0; i < n; i++)
            out.push_back({scored[i].first, store[scored[i].second]});
        return out;
    }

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

bool DocumentDB::hasDocument(int docId)
{
    std::lock_guard<std::mutex> lk(mu);
    for (const auto &[id, item] : store)
        if (item.docId == docId)
            return true;
    return false;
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

DocumentDB::RemoveReport DocumentDB::removeBatch(const std::vector<int> &ids,
                                                 const std::vector<int> &docIds)
{
    std::lock_guard<std::mutex> lk(mu);
    RemoveReport report;

    std::set<int> targets;
    for (int id : ids)
    {
        if (store.count(id))
            targets.insert(id);
        else if (std::find(report.missingIds.begin(), report.missingIds.end(), id) == report.missingIds.end())
            report.missingIds.push_back(id);
    }

    std::set<int> wanted(docIds.begin(), docIds.end()), found;
    for (const auto &[id, d] : store)
        if (wanted.count(d.docId))
        {
            targets.insert(id);
            found.insert(d.docId);
        }
    for (int docId : wanted)
        if (!found.count(docId))
            report.missingDocIds.push_back(docId);

    std::sort(report.missingIds.begin(), report.missingIds.end());
    if (!report.missingIds.empty() || !report.missingDocIds.empty())
        return report;   // all or nothing: refuse before changing anything

    // Persist first, in one transaction; memory changes only after COMMIT.
    if (storage)
    {
        StorageManager::Transaction tx(*storage);
        bool ok = tx.active();
        for (auto it = targets.begin(); ok && it != targets.end(); ++it)
            ok = storage->deleteDocument(*it);
        if (!ok || !tx.commit())
        {
            report.storageFailed = true;
            return report;   // ~Transaction rolls back
        }
    }

    for (int id : targets)
    {
        store.erase(id);
        hnsw.remove(id);
        bf.remove(id);
        report.removed.push_back(id);
    }
    return report;
}

std::vector<DocItem> DocumentDB::all()
{
    std::lock_guard<std::mutex> lk(mu);

    std::vector<DocItem> r;
    r.reserve(store.size());

    for (auto &[id, v] : store)
        r.push_back(v);

    std::sort(r.begin(), r.end(), [](const DocItem &a, const DocItem &b) { return a.id < b.id; });
    return r;
}

std::vector<DocumentDB::DocSummary> DocumentDB::documents()
{
    std::lock_guard<std::mutex> lk(mu);

    std::map<int, DocSummary> byDoc;   // ordered by docId
    std::vector<int> ids;
    for (const auto &[id, d] : store)
        ids.push_back(id);
    std::sort(ids.begin(), ids.end());

    for (int id : ids)
    {
        const DocItem &d = store[id];
        auto it = byDoc.find(d.docId);
        if (it == byDoc.end())
            it = byDoc.emplace(d.docId, DocSummary{d.docId, d.docTitle, d.sourceType, d.originalFile,
                                                   d.createdAt, {}, d.chunkCount}).first;
        it->second.chunkIds.push_back(id);
    }

    std::vector<DocSummary> out;
    for (auto &[docId, s] : byDoc)
        out.push_back(std::move(s));
    return out;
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

size_t DocumentDB::documentCount()
{
    std::lock_guard<std::mutex> lk(mu);

    std::set<int> docs;
    for (const auto &[id, d] : store)
        docs.insert(d.docId);
    return docs.size();
}

int DocumentDB::getDims()
{
    std::lock_guard<std::mutex> lk(mu);

    return dims;
}
