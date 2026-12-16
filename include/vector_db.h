#pragma once

#include <unordered_map>
#include <vector>
#include <string>
#include <mutex>
#include <chrono>

#include "vector_item.h"
#include "distance_utils.h"
#include "bruteforce.h"
#include "kdtree.h"
#include "hnsw.h"
#include "storage_manager.h"

class VectorDB{

private:

    std::unordered_map<int, VectorItem> store;
    BruteForce bf;
    KDTree kdt;
    HNSW hnsw;
    std::mutex mu;
    StorageManager* storage;
    int nextId = 1;

public:

    const int dims;

    explicit VectorDB(int d, StorageManager* storage);

    int insert(const std::string &meta, const std::string &cat,
            const std::vector<float> &emb, DistFn dist);

    struct NewVector
    {
        std::string meta, cat;
        std::vector<float> emb;
    };

    // Inserts all vectors atomically (one SQLite transaction): on success
    // `ids` holds their ids in order; on failure (a wrong-sized vector, an
    // empty batch or a SQLite error) nothing is stored and no id is used up.
    bool insertBatch(const std::vector<NewVector> &items, std::vector<int> &ids, DistFn dist);

    // false if the id does not exist or SQLite failed; use contains() to tell them apart.
    bool remove(int id);

    bool contains(int id);

    struct Hit
    {
        int id;
        std::string meta, cat;
        std::vector<float> emb;
        float dist;
    };
    struct SearchOut
    {
        std::vector<Hit> hits;
        long long us;
        std::string algo, metric;
    };

    SearchOut search(const std::vector<float> &q, int k,
                    const std::string &metric, const std::string &algo);

    struct BenchOut
    {
        long long bfUs, kdUs, hnswUs;
        int n;
    };

    BenchOut benchmark(const std::vector<float> &q, int k, const std::string &metric);

    // Ordered by id.
    std::vector<VectorItem> all();

    HNSW::GraphInfo hnswInfo();

    void loadFromStorage();

    size_t size();

    };