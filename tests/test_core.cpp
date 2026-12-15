// Unit tests: distance metrics, chunker, JSON helpers, search indexes.

#include "test_framework.h"

#include "bruteforce.h"
#include "chunker.h"
#include "distance_utils.h"
#include "hnsw.h"
#include "json_utils.h"
#include "kdtree.h"

#include <cmath>
#include <random>
#include <set>

static bool approx(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) < eps; }

// ── distance metrics ────────────────────────────────────────────────

TEST(distance_euclidean_manhattan_known_values) {
    CHECK(approx(euclidean({0, 0}, {3, 4}), 5.0f));
    CHECK(approx(manhattan({0, 0}, {3, 4}), 7.0f));
    CHECK(approx(manhattan({1, -1}, {-1, 1}), 4.0f));
}

TEST(distance_cosine_known_values) {
    CHECK(approx(cosine({1, 2, 3}, {2, 4, 6}), 0.0f));   // same direction
    CHECK(approx(cosine({1, 0}, {0, 1}), 1.0f));         // orthogonal
    CHECK(approx(cosine({1, 0}, {-1, 0}), 2.0f));        // opposite
    CHECK(approx(cosine({0, 0}, {1, 1}), 1.0f));         // zero vector guarded
}

TEST(distance_getDistFn_selects_metric_and_defaults_to_euclidean) {
    CHECK(approx(getDistFn("cosine")({1, 0}, {0, 1}), 1.0f));
    CHECK(approx(getDistFn("manhattan")({0, 0}, {3, 4}), 7.0f));
    CHECK(approx(getDistFn("euclidean")({0, 0}, {3, 4}), 5.0f));
    CHECK(approx(getDistFn("unknown")({0, 0}, {3, 4}), 5.0f));
}

// ── chunker ─────────────────────────────────────────────────────────

static std::string words(int n, int start = 0) {
    std::string s;
    for (int i = start; i < start + n; i++) s += (i > start ? " w" : "w") + std::to_string(i);
    return s;
}

TEST(chunker_empty_and_whitespace_give_no_chunks) {
    CHECK(chunkText("").empty());
    CHECK(chunkText("   \n\t ").empty());
}

TEST(chunker_short_text_is_one_chunk_unchanged) {
    auto c = chunkText("hello  world", 250, 30);
    CHECK_EQ(c.size(), 1u);
    CHECK_EQ(c[0], std::string("hello  world"));
}

TEST(chunker_long_text_overlaps_and_covers_all_words) {
    auto c = chunkText(words(600), 250, 30);   // step 220: starts at 0, 220, 440
    CHECK_EQ(c.size(), 3u);
    CHECK_EQ(c[0], words(250, 0));
    CHECK_EQ(c[1], words(250, 220));
    CHECK_EQ(c[2], words(160, 440));
}

TEST(chunker_exact_boundary_is_one_chunk) {
    CHECK_EQ(chunkText(words(250), 250, 30).size(), 1u);
    CHECK_EQ(chunkText(words(251), 250, 30).size(), 2u);
}

// ── JSON helpers ────────────────────────────────────────────────────

TEST(json_jS_escapes_quotes_backslashes_and_whitespace) {
    CHECK_EQ(jS("a\"b\\c\nd\te"), std::string("\"a\\\"b\\\\c\\nd\\te\""));
}

TEST(json_extractStr_reads_value_and_basic_escapes) {
    std::string b = R"({"title" : "Hi \"there\"\nline2", "x":"y"})";
    CHECK_EQ(extractStr(b, "title"), std::string("Hi \"there\"\nline2"));
    CHECK_EQ(extractStr(b, "x"), std::string("y"));
    CHECK_EQ(extractStr(b, "missing"), std::string(""));
}

TEST(json_extractInt_reads_value_or_default) {
    CHECK_EQ(extractInt(R"({"k": 7})", "k", 3), 7);
    CHECK_EQ(extractInt(R"({"q":"a"})", "k", 3), 3);
    CHECK_EQ(extractInt(R"({"k":"abc"})", "k", 3), 3);
}

TEST(json_parseVec_skips_garbage) {
    auto v = parseVec("1.5, x, -2,3e1");
    CHECK_EQ(v.size(), 3u);
    CHECK(approx(v[0], 1.5f) && approx(v[1], -2.0f) && approx(v[2], 30.0f));
}

TEST(json_parseBody_valid_and_invalid) {
    std::string meta, cat;
    std::vector<float> emb;
    CHECK(parseBody(R"({"metadata":"m","category":"c","embedding":[1,2,3]})", meta, cat, emb));
    CHECK_EQ(meta, std::string("m"));
    CHECK_EQ(cat, std::string("c"));
    CHECK_EQ(emb.size(), 3u);
    CHECK(!parseBody(R"({"metadata":"m"})", meta, cat, emb));            // no embedding
    CHECK(!parseBody(R"({"embedding":[1,2]})", meta, cat, emb));         // no metadata
}

KNOWN_BUG(json_extractStr_decodes_unicode_escapes,
          "\\uXXXX escapes are not decoded (Ollama sends \\u003c etc.)") {
    // Not a raw string: GCC would turn é into a real UTF-8 char at compile time.
    CHECK_EQ(extractStr("{\"t\":\"caf\\u00e9 \\u003cb\\u003e\"}", "t"), std::string("caf\xC3\xA9 <b>"));
}

// ── search indexes ──────────────────────────────────────────────────

static std::vector<VectorItem> randomItems(int n, int dims, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<VectorItem> items;
    for (int i = 1; i <= n; i++) {
        VectorItem v{i, "item" + std::to_string(i), "c", std::vector<float>(dims)};
        for (auto& x : v.emb) x = u(rng);
        items.push_back(v);
    }
    return items;
}

// Fraction of the true top-k (by brute force) that `found` returned.
static double recall(const std::vector<std::pair<float, int>>& truth,
                     const std::vector<std::pair<float, int>>& found) {
    std::set<int> t;
    for (auto& p : truth) t.insert(p.second);
    int hit = 0;
    for (auto& p : found) hit += t.count(p.second);
    return truth.empty() ? 1.0 : (double)hit / truth.size();
}

struct IndexFixture {
    static constexpr int N = 500, D = 16, K = 10, Q = 25;
    std::vector<VectorItem> items = randomItems(N, D, 7);
    std::vector<VectorItem> queries = randomItems(Q, D, 99);
    BruteForce bf;
    IndexFixture() { for (auto& v : items) bf.insert(v); }
};

static double kdRecall(const std::string& metric) {
    IndexFixture f;
    KDTree kd(IndexFixture::D);
    for (auto& v : f.items) kd.insert(v);
    auto dist = getDistFn(metric);
    double total = 0;
    for (auto& q : f.queries)
        total += recall(f.bf.knn(q.emb, IndexFixture::K, dist), kd.knn(q.emb, IndexFixture::K, dist));
    return total / IndexFixture::Q;
}

static double hnswRecall(const std::string& buildMetric, const std::string& searchMetric) {
    IndexFixture f;
    HNSW h(16, 200);
    for (auto& v : f.items) h.insert(v, getDistFn(buildMetric));
    auto dist = getDistFn(searchMetric);
    double total = 0;
    for (auto& q : f.queries)
        total += recall(f.bf.knn(q.emb, IndexFixture::K, dist), h.knn(q.emb, IndexFixture::K, 50, dist));
    return total / IndexFixture::Q;
}

TEST(bruteforce_returns_sorted_k_and_handles_k_larger_than_n) {
    BruteForce bf;
    for (auto& v : randomItems(5, 4, 1)) bf.insert(v);
    auto r = bf.knn({0, 0, 0, 0}, 3, euclidean);
    CHECK_EQ(r.size(), 3u);
    CHECK(r[0].first <= r[1].first && r[1].first <= r[2].first);
    CHECK_EQ(bf.knn({0, 0, 0, 0}, 50, euclidean).size(), 5u);
}

TEST(bruteforce_remove_excludes_item) {
    BruteForce bf;
    auto items = randomItems(5, 4, 1);
    for (auto& v : items) bf.insert(v);
    bf.remove(items[0].id);
    for (auto& p : bf.knn(items[0].emb, 5, euclidean)) CHECK(p.second != items[0].id);
}

TEST(kdtree_exact_for_euclidean) { CHECK_EQ(kdRecall("euclidean"), 1.0); }

TEST(kdtree_exact_for_manhattan) { CHECK_EQ(kdRecall("manhattan"), 1.0); }

KNOWN_BUG(kdtree_exact_for_cosine,
          "KD-tree pruning (|diff| < best) is only valid for euclidean/manhattan") {
    CHECK_EQ(kdRecall("cosine"), 1.0);
}

TEST(kdtree_rebuild_replaces_contents) {
    auto items = randomItems(20, 4, 3);
    KDTree kd(4);
    for (auto& v : items) kd.insert(v);
    kd.rebuild({items[0]});
    auto r = kd.knn(items[5].emb, 5, euclidean);
    CHECK_EQ(r.size(), 1u);
    CHECK_EQ(r[0].second, items[0].id);
}

TEST(hnsw_recall_at_10_cosine_is_high) {
    double r = hnswRecall("cosine", "cosine");
    if (r < 0.9) throw vt::Failure{"recall " + std::to_string(r)};
}

TEST(hnsw_recall_at_10_euclidean_is_high) {
    double r = hnswRecall("euclidean", "euclidean");
    if (r < 0.9) throw vt::Failure{"recall " + std::to_string(r)};
}

TEST(hnsw_empty_index_returns_nothing) {
    HNSW h;
    CHECK(h.knn({1, 2}, 5, 50, cosine).empty());
}

TEST(hnsw_removed_item_never_returned) {
    auto items = randomItems(100, 8, 5);
    HNSW h;
    for (auto& v : items) h.insert(v, cosine);
    for (int i = 0; i < 10; i++) h.remove(items[i].id);
    CHECK_EQ(h.size(), 90u);
    for (int i = 0; i < 10; i++)
        for (auto& p : h.knn(items[i].emb, 10, 50, cosine)) CHECK(p.second > items[9].id);
}

TEST(hnsw_remove_all_then_insert_works) {
    auto items = randomItems(5, 4, 2);
    HNSW h;
    for (auto& v : items) h.insert(v, cosine);
    for (auto& v : items) h.remove(v.id);
    CHECK(h.knn(items[0].emb, 3, 50, cosine).empty());
    h.insert(items[0], cosine);
    auto r = h.knn(items[0].emb, 3, 50, cosine);
    CHECK_EQ(r.size(), 1u);
    CHECK_EQ(r[0].second, items[0].id);
}

TEST(all_indexes_return_nothing_for_k_zero_or_negative) {
    auto items = randomItems(20, 4, 4);
    BruteForce bf;
    KDTree kd(4);
    HNSW h;
    for (auto& v : items) { bf.insert(v); kd.insert(v); h.insert(v, cosine); }
    for (int k : {0, -1, -100}) {
        CHECK(bf.knn(items[0].emb, k, euclidean).empty());
        CHECK(kd.knn(items[0].emb, k, euclidean).empty());   // used to crash (empty heap top())
        CHECK(h.knn(items[0].emb, k, 50, cosine).empty());
    }
}
