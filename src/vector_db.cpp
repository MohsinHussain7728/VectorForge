#include "vector_db.h"

#include "logger.h"

#include <algorithm>

VectorDB::VectorDB(int d, StorageManager* storage)
    : kdt(d),
      hnsw(16,200),
      storage(storage),
      dims(d)
{
}


void VectorDB::loadFromStorage()
{
    std::lock_guard<std::mutex> lk(mu);

    if (!storage)
        return;

    std::vector<VectorItem> vectors = storage->loadVectors();

    for (const auto& v : vectors)
    {
        // A wrong-sized vector would make the KD-tree and the distance
        // functions read past the end of the array.
        if ((int)v.emb.size() != dims)
        {
            LOG_WARN("VectorDB", "skipping stored vector " << v.id << ": " << v.emb.size() << " dims, expected " << dims);
            continue;
        }

        store[v.id] = v;

        bf.insert(v);
        kdt.insert(v);

        // Use cosine distance while rebuilding HNSW.
        hnsw.insert(v, getDistFn("cosine"));

        if (v.id >= nextId)
            nextId = v.id + 1;
    }

    // Rows skipped above still own their ids: never hand those out again.
    nextId = std::max(nextId, storage->maxVectorId() + 1);
}



int VectorDB::insert(const std::string &meta, const std::string &cat,
                     const std::vector<float> &emb, DistFn dist)
{
    std::lock_guard<std::mutex> lk(mu);

    if ((int)emb.size() != dims)
        return -1;

    VectorItem v{nextId, meta, cat, emb};

    // Persist first: if SQLite fails, nothing in memory has changed.
    if (storage && !storage->saveVector(v))
        return -1;

    nextId++;
    store[v.id] = v;
    bf.insert(v);
    kdt.insert(v);
    hnsw.insert(v, dist);

    return v.id;
}

bool VectorDB::insertBatch(const std::vector<NewVector> &items, std::vector<int> &ids, DistFn dist)
{
    std::lock_guard<std::mutex> lk(mu);
    ids.clear();

    if (items.empty())
        return false;
    for (const auto &it : items)
        if ((int)it.emb.size() != dims)
            return false;

    std::vector<VectorItem> rows;
    for (size_t i = 0; i < items.size(); i++)
        rows.push_back({nextId + (int)i, items[i].meta, items[i].cat, items[i].emb});

    // Persist first, in one transaction; memory changes only after COMMIT.
    if (storage)
    {
        StorageManager::Transaction tx(*storage);
        if (!tx.active())
            return false;
        for (const auto &v : rows)
            if (!storage->saveVector(v))
                return false;   // ~Transaction rolls back
        if (!tx.commit())
            return false;
    }

    nextId += (int)rows.size();
    for (const auto &v : rows)
    {
        store[v.id] = v;
        bf.insert(v);
        kdt.insert(v);
        hnsw.insert(v, dist);
        ids.push_back(v.id);
    }
    return true;
}

bool VectorDB::remove(int id)
{
    std::lock_guard<std::mutex> lk(mu);

    if (!store.count(id))
        return false;

    // Delete from SQLite first: if that fails, keep the vector in memory too,
    // so memory and disk still agree.
    if (storage && !storage->deleteVector(id))
        return false;

    store.erase(id);
    bf.remove(id);
    hnsw.remove(id);

    std::vector<VectorItem> rem;
    for (auto &[i, v] : store)
        rem.push_back(v);

    kdt.rebuild(rem);

    return true;
}

VectorDB::SearchOut VectorDB::search(const std::vector<float> &q, int k,
                                     const std::string &metric, const std::string &algo)
{
    std::lock_guard<std::mutex> lk(mu);
    auto dfn = getDistFn(metric);
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<std::pair<float, int>> raw;
    // A wrong-sized query gets no results: the distance functions assume equal sizes.
    if ((int)q.size() == dims)
    {
        if (algo == "bruteforce")
            raw = bf.knn(q, k, dfn);
        else if (algo == "kdtree")
            raw = kdt.knn(q, k, dfn);
        else
            raw = hnsw.knn(q, k, 50, dfn);
    }

    long long us = std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::high_resolution_clock::now() - t0)
                       .count();

    SearchOut out;
    out.us = us;
    out.algo = algo;
    out.metric = metric;
    for (auto &[d, id] : raw)
        if (store.count(id))
            out.hits.push_back({id, store[id].metadata, store[id].category, store[id].emb, d});
    return out;
}

VectorDB::BenchOut VectorDB::benchmark(const std::vector<float> &q, int k, const std::string &metric)
{
    std::lock_guard<std::mutex> lk(mu);
    if ((int)q.size() != dims)
        return {0, 0, 0, (int)store.size()};
    auto dfn = getDistFn(metric);
    auto time = [&](auto fn) -> long long
    {
        auto t = std::chrono::high_resolution_clock::now();
        fn();
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::high_resolution_clock::now() - t)
            .count();
    };
    return {
        time([&]
             { bf.knn(q, k, dfn); }),
        time([&]
             { kdt.knn(q, k, dfn); }),
        time([&]
             { hnsw.knn(q, k, 50, dfn); }),
        (int)store.size()};
}

std::vector<VectorItem> VectorDB::all()
{
    std::lock_guard<std::mutex> lk(mu);
    std::vector<VectorItem> r;
    r.reserve(store.size());
    for (auto &[id, v] : store)
        r.push_back(v);
    std::sort(r.begin(), r.end(), [](const VectorItem &a, const VectorItem &b) { return a.id < b.id; });
    return r;
}

HNSW::GraphInfo VectorDB::hnswInfo()
{
    std::lock_guard<std::mutex> lk(mu);
    return hnsw.getInfo();
}

bool VectorDB::contains(int id)
{
    std::lock_guard<std::mutex> lk(mu);
    return store.count(id) > 0;
}

size_t VectorDB::size()
{
    std::lock_guard<std::mutex> lk(mu);
    return store.size();
}
