// Unit tests: distance metrics, chunker, JSON helpers, search indexes.

#include "test_framework.h"

#include "bruteforce.h"
#include "chunker.h"
#include "rag.h"
#include "distance_utils.h"
#include "hnsw.h"
#include "json_utils.h"
#include "kdtree.h"
#include "logger.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <regex>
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

// ── sentence and paragraph chunking (Sprint 5) ──────────────────────

// "Item <i> has five words." sentences (5 words each).
static std::string sentences(int n, int start = 0) {
    std::string s;
    for (int i = start; i < start + n; i++) s += (i > start ? " Item " : "Item ") + std::to_string(i) + " has five words.";
    return s;
}

TEST(chunker_strategy_names) {
    ChunkStrategy s = ChunkStrategy::Words;
    CHECK(parseChunkStrategy("sentences", s) && s == ChunkStrategy::Sentences);
    CHECK(parseChunkStrategy("paragraphs", s) && s == ChunkStrategy::Paragraphs);
    CHECK(parseChunkStrategy("words", s) && s == ChunkStrategy::Words);
    CHECK(!parseChunkStrategy("Sentences", s));
    CHECK(!parseChunkStrategy("", s));
    CHECK_EQ(std::string(chunkStrategyName(ChunkStrategy::Paragraphs)), std::string("paragraphs"));
}

TEST(chunker_split_sentences) {
    std::vector<bool> para;
    auto s = splitSentences("Levels of 0.5 to 1.2 mg are fine. E. coli is urgent! Is it \"safe\"? Yes.\n\n"
                            "New  paragraph\there (see below.) Next one\nends without a period", &para);
    CHECK_EQ(s.size(), 6u);
    CHECK_EQ(s[0], std::string("Levels of 0.5 to 1.2 mg are fine."));   // decimals do not end sentences
    CHECK_EQ(s[1], std::string("E. coli is urgent!"));                  // nor ". " before lower case
    CHECK_EQ(s[2], std::string("Is it \"safe\"?"));
    CHECK_EQ(s[3], std::string("Yes."));
    CHECK_EQ(s[4], std::string("New paragraph here (see below.)"));     // closing bracket kept, space collapsed
    CHECK_EQ(s[5], std::string("Next one ends without a period"));
    CHECK((para == std::vector<bool>{true, false, false, false, true, false}));
    CHECK(splitSentences("  \n ").empty());
}

TEST(chunker_sentences_keep_sentences_whole) {
    ChunkConfig c{22, 6, ChunkStrategy::Sentences};
    auto ch = chunkText(sentences(10), c);   // 50 words; 4 sentences (20 words) fit a chunk
    CHECK_EQ(ch.size(), 3u);
    CHECK_EQ(ch[0], sentences(4, 0));
    CHECK_EQ(ch[1], sentences(4, 3));        // the last sentence (5 words <= overlap 6) is repeated
    CHECK_EQ(ch[2], sentences(4, 6));
    for (int i = 0; i < 10; i++) {           // every sentence is whole in some chunk
        bool found = false;
        for (const auto& x : ch) found = found || x.find(sentences(1, i)) != std::string::npos;
        CHECK(found);
    }
    CHECK_EQ(chunkText(sentences(10), ChunkConfig{22, 0, ChunkStrategy::Sentences}).size(), 3u);
    CHECK_EQ(chunkText(sentences(10), ChunkConfig{22, 0, ChunkStrategy::Sentences})[1], sentences(4, 4));
}

TEST(chunker_sentences_never_exceed_the_size) {
    std::string longSentence = "Start " + words(48) + ".";        // 49 words, one sentence
    std::string text = sentences(2) + " " + longSentence + " " + sentences(2, 2);
    ChunkConfig c{20, 4, ChunkStrategy::Sentences};
    auto ch = chunkText(text, c);
    for (const auto& x : ch) {
        std::istringstream ss(x);
        std::string w;
        int n = 0;
        while (ss >> w) n++;
        CHECK(n <= 20);
    }
    CHECK_EQ(ch.front(), sentences(2));
    CHECK_EQ(ch.back(), sentences(2, 2));
    CHECK(ch.size() >= 5u);                  // the long sentence became word windows
}

TEST(chunker_paragraphs_break_at_paragraphs) {
    // Paragraphs of 15, 10 and 5 words; chunks of up to 25.
    std::string text = sentences(3, 0) + "\n\n" + sentences(2, 3) + "\n\n" + sentences(1, 5);
    ChunkConfig sentencesCfg{25, 0, ChunkStrategy::Sentences};
    ChunkConfig paragraphsCfg{25, 0, ChunkStrategy::Paragraphs};
    auto s = chunkText(text, sentencesCfg);  // packs 5 sentences, ignoring the breaks
    CHECK_EQ(s.size(), 2u);
    CHECK_EQ(s[0], sentences(3, 0) + "\n\n" + sentences(2, 3));   // paragraph break kept inside a chunk
    CHECK_EQ(s[1], sentences(1, 5));
    auto p = chunkText(text, paragraphsCfg);
    CHECK_EQ(p.size(), 2u);
    CHECK_EQ(p[0], sentences(3, 0));         // 15 of 25 words: at least half full, so the break ends it
    CHECK_EQ(p[1], sentences(2, 3) + "\n\n" + sentences(1, 5));   // 10 words: under half, the break does not
}

TEST(chunker_strategies_short_and_empty_text) {
    for (auto st : {ChunkStrategy::Words, ChunkStrategy::Sentences, ChunkStrategy::Paragraphs}) {
        ChunkConfig c{250, 30, st};
        CHECK(chunkText("", c).empty());
        CHECK(chunkText(" \n\n ", c).empty());
        auto one = chunkText("Short  text.\n\nTwo paragraphs.", c);
        CHECK_EQ(one.size(), 1u);
        CHECK_EQ(one[0], std::string("Short  text.\n\nTwo paragraphs."));   // unchanged
    }
    CHECK((chunkText(words(600), ChunkConfig{250, 30, ChunkStrategy::Words}) == chunkText(words(600), 250, 30)));
}

// ── JSON helpers (nlohmann-based) ───────────────────────────────────

static Json parsed(const std::string& text) { return Json::parse(text); }

TEST(json_getString_checks_type) {
    std::string v;
    auto j = parsed(R"({"s":"caf\u00e9 \ud83d\ude00","n":3,"z":null})");
    CHECK(getString(j, "s", v) == FieldStatus::Ok);
    CHECK_EQ(v, std::string("caf\xC3\xA9 \xF0\x9F\x98\x80"));      // \u escapes + surrogate pair decoded
    CHECK(getString(j, "n", v) == FieldStatus::Invalid);
    CHECK(getString(j, "z", v) == FieldStatus::Missing);
    CHECK(getString(j, "absent", v) == FieldStatus::Missing);
}

TEST(json_field_names_inside_strings_are_not_confused) {
    // The old text-search parser found "title" inside the text value first.
    std::string v;
    auto j = parsed(R"({"text":"the \"title\": is here","title":"Real"})");
    CHECK(getString(j, "title", v) == FieldStatus::Ok);
    CHECK_EQ(v, std::string("Real"));
}

TEST(json_getInt_accepts_only_integers_in_range) {
    int v = 0;
    CHECK(getInt(parsed(R"({"k":7})"), "k", v) == FieldStatus::Ok && v == 7);
    CHECK(getInt(parsed(R"({"k":-3})"), "k", v) == FieldStatus::Ok && v == -3);
    CHECK(getInt(parsed(R"({})"), "k", v) == FieldStatus::Missing);
    for (const char* bad : {R"({"k":"3"})", R"({"k":3.5})", R"({"k":true})", R"({"k":1e2})",
                            R"({"k":99999999999})", R"({"k":18446744073709551615})", R"({"k":[1]})"})
        if (getInt(parsed(bad), "k", v) != FieldStatus::Invalid)
            throw vt::Failure{std::string("expected Invalid for ") + bad};
}

TEST(json_getFloatArray_requires_finite_numbers) {
    std::vector<float> v;
    CHECK(getFloatArray(parsed(R"({"e":[1, -2.5, 3e2]})"), "e", v) == FieldStatus::Ok);
    CHECK(v.size() == 3 && approx(v[2], 300.0f));
    CHECK(getFloatArray(parsed(R"({"e":[]})"), "e", v) == FieldStatus::Ok && v.empty());
    CHECK(getFloatArray(parsed(R"({})"), "e", v) == FieldStatus::Missing);
    for (const char* bad : {R"({"e":"1,2"})", R"({"e":[1,"x"]})", R"({"e":[1,null]})",
                            R"({"e":[true]})", R"({"e":[1e300]})"})   // 1e300 overflows float
        if (getFloatArray(parsed(bad), "e", v) != FieldStatus::Invalid)
            throw vt::Failure{std::string("expected Invalid for ") + bad};
}

TEST(json_dumpJson_escapes_keeps_order_and_survives_bad_utf8) {
    CHECK_EQ(dumpJson(Json{{"b", 1}, {"a", 2}}), std::string(R"({"b":1,"a":2})"));      // insertion order
    CHECK_EQ(dumpJson(Json{{"t", std::string("a\x01" "b\"c\n")}}), std::string(R"({"t":"a\u0001b\"c\n"})"));
    CHECK_EQ(dumpJson(Json{{"t", "caf\xC3\xA9"}}), std::string("{\"t\":\"caf\xC3\xA9\"}"));  // UTF-8 kept
    CHECK_EQ(dumpJson(Json{{"t", "bad\xFF"}}), std::string("{\"t\":\"bad\xEF\xBF\xBD\"}"));  // invalid -> U+FFFD
}

TEST(json_roundTo_gives_compact_numbers) {
    CHECK_EQ(dumpJson(Json{roundTo(0.1f, 4)}), std::string("[0.1]"));
    CHECK_EQ(dumpJson(roundedArray({0.123456f, -2.0f}, 4)), std::string("[0.1235,-2.0]"));
    CHECK_EQ(dumpJson(Json{roundTo(-0.0000001f, 6)}), std::string("[0.0]"));   // no "-0.0"
}

TEST(json_utf8Truncate_keeps_whole_characters) {
    std::string s = "caf\xC3\xA9!";   // é is 2 bytes at index 3-4
    CHECK_EQ(utf8Truncate(s, 4), std::string("caf"));
    CHECK_EQ(utf8Truncate(s, 5), std::string("caf\xC3\xA9"));
    CHECK_EQ(utf8Truncate(s, 99), s);
    CHECK_EQ(utf8Truncate("abc", 2), std::string("ab"));
}

TEST(json_parseJsonBody_and_sendError_follow_the_contract) {
    httplib::Request req;
    httplib::Response res;
    Json body;
    req.body = "{not json";
    CHECK(!parseJsonBody(req, res, body));
    CHECK_EQ(res.status, 400);
    auto e = Json::parse(res.body);
    CHECK_EQ(e["code"].get<std::string>(), std::string("invalid_json"));
    CHECK(e["error"].get<std::string>().find("not valid JSON") != std::string::npos);
    CHECK_EQ(e.size(), 2u);   // exactly {"error","code"}

    req.body = "[1,2]";
    CHECK(!parseJsonBody(req, res, body));
    CHECK(Json::parse(res.body)["error"].get<std::string>().find("JSON object") != std::string::npos);

    req.body = "{\"a\":1}";
    CHECK(parseJsonBody(req, res, body));
    CHECK_EQ(body["a"].get<int>(), 1);
}

TEST(json_parseIntStrict) {
    int v = -1;
    CHECK(parseIntStrict("42", v) && v == 42);
    CHECK(parseIntStrict("-7", v) && v == -7);
    for (const char* bad : {"", "+1", " 1", "1 ", "1.5", "1e3", "abc", "99999999999"})
        CHECK(!parseIntStrict(bad, v));
}

TEST(json_parseVecStrict) {
    std::vector<float> v;
    CHECK(parseVecStrict("1, -2.5,3e2", v) && v.size() == 3 && approx(v[2], 300.0f));
    for (const char* bad : {"", "1,,2", "1,x", "1,2,", "nan,1", "inf", "1e999", "1 2"})
        CHECK(!parseVecStrict(bad, v));
}

// ── logger ──────────────────────────────────────────────────────────

// Captures what the logger writes while `fn` runs.
static std::string captureLog(const std::function<void()>& fn) {
    std::ostringstream buf;
    logger::setSink(&buf);
    fn();
    logger::setSink(nullptr);
    return buf.str();
}

static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);   // "" removes the variable
#else
    if (*value) setenv(name, value, 1); else unsetenv(name);
#endif
}

TEST(logger_line_format) {
    auto out = captureLog([] { LOG_INFO("Comp", "hello " << 42); });
    std::regex line(R"(^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z INFO  \[Comp\] hello 42\n$)");
    if (!std::regex_match(out, line)) throw vt::Failure{"unexpected log line: " + out};
}

TEST(logger_level_filtering) {
    LogLevel before = logger::level();
    logger::setLevel(LogLevel::Warn);
    auto out = captureLog([] {
        LOG_DEBUG("C", "d");
        LOG_INFO("C", "i");
        LOG_WARN("C", "w");
        LOG_ERROR("C", "e");
    });
    logger::setLevel(before);
    CHECK(out.find("] i") == std::string::npos && out.find("] d") == std::string::npos);
    CHECK(out.find("WARN  [C] w") != std::string::npos);
    CHECK(out.find("ERROR [C] e") != std::string::npos);
}

TEST(logger_level_from_name_and_env) {
    LogLevel l;
    CHECK(logger::parseLevel("DEBUG", l) && l == LogLevel::Debug);
    CHECK(logger::parseLevel("warning", l) && l == LogLevel::Warn);
    CHECK(logger::parseLevel("off", l) && l == LogLevel::Off);
    CHECK(!logger::parseLevel("loud", l));

    LogLevel before = logger::level();
    setEnv("VF_LOG_LEVEL", "error");
    CHECK(logger::configureFromEnv());
    CHECK(logger::level() == LogLevel::Error);
    setEnv("VF_LOG_LEVEL", "loud");
    CHECK(!logger::configureFromEnv());
    CHECK(logger::level() == LogLevel::Error);   // unchanged by an invalid value
    setEnv("VF_LOG_LEVEL", "");
    logger::setLevel(before);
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

// ── configurable chunking (Task 6) ──────────────────────────────────

TEST(chunker_custom_size_and_overlap) {
    auto c = chunkText(words(25), 10, 2);   // step 8: [0,10) [8,18) [16,25)
    CHECK_EQ(c.size(), 3u);
    CHECK_EQ(c[0], words(10));
    CHECK_EQ(c[1], words(10, 8));
    CHECK_EQ(c[2], words(9, 16));
}

TEST(chunker_overlap_not_smaller_than_size_terminates) {
    // Used to loop forever (step <= 0); now advances one word at a time.
    auto c = chunkText(words(12), 10, 10);
    CHECK_EQ(c.size(), 3u);
    CHECK(chunkText(words(12), 10, 50).size() == 3u);
    CHECK(chunkText(words(12), 0, 0).size() == 12u);   // size clamped to 1 word
}

TEST(chunk_config_validation) {
    CHECK(validateChunkConfig({250, 30}));
    CHECK(validateChunkConfig({kMinChunkWords, 0}));
    CHECK(validateChunkConfig({kMaxChunkWords, kMaxChunkWords / 2}));
    std::string why;
    CHECK(!validateChunkConfig({kMinChunkWords - 1, 0}, &why));
    CHECK(why.find("chunk size") != std::string::npos);
    CHECK(!validateChunkConfig({kMaxChunkWords + 1, 0}));
    CHECK(!validateChunkConfig({100, 51}, &why));
    CHECK(why.find("overlap") != std::string::npos);
    CHECK(!validateChunkConfig({100, -1}));
}

TEST(chunk_config_from_env) {
    setEnv("VF_CHUNK_WORDS", "");
    setEnv("VF_CHUNK_OVERLAP", "");
    setEnv("VF_CHUNK_STRATEGY", "");
    ChunkConfig d = chunkConfigFromEnv();
    CHECK_EQ(d.words, 100);
    CHECK_EQ(d.overlap, 15);
    CHECK(d.strategy == ChunkStrategy::Sentences);

    setEnv("VF_CHUNK_STRATEGY", "paragraphs");
    CHECK(chunkConfigFromEnv().strategy == ChunkStrategy::Paragraphs);
    setEnv("VF_CHUNK_STRATEGY", "chapters");
    ChunkConfig bad;
    std::string slog = captureLog([&] { bad = chunkConfigFromEnv(); });
    CHECK(bad.strategy == ChunkConfig().strategy);
    CHECK(slog.find("VF_CHUNK_STRATEGY") != std::string::npos);
    setEnv("VF_CHUNK_STRATEGY", "");

    setEnv("VF_CHUNK_WORDS", "120");
    setEnv("VF_CHUNK_OVERLAP", "20");
    ChunkConfig c = chunkConfigFromEnv();
    CHECK_EQ(c.words, 120);
    CHECK_EQ(c.overlap, 20);

    setEnv("VF_CHUNK_OVERLAP", "100");   // more than half of 120: whole config rejected
    std::string log = captureLog([&] { c = chunkConfigFromEnv(); });
    CHECK_EQ(c.words, ChunkConfig().words);
    CHECK(log.find("ignored") != std::string::npos);

    setEnv("VF_CHUNK_WORDS", "lots");
    setEnv("VF_CHUNK_OVERLAP", "");
    log = captureLog([&] { c = chunkConfigFromEnv(); });
    CHECK_EQ(c.words, ChunkConfig().words);
    CHECK(log.find("not a number") != std::string::npos);

    setEnv("VF_CHUNK_WORDS", "");
}

// ── retrieval settings (Sprint 5) ───────────────────────────────────

TEST(retrieval_config_validation) {
    CHECK(validateRetrievalConfig({3, 0.7f}));
    CHECK(validateRetrievalConfig({1, 0.0001f}));
    CHECK(validateRetrievalConfig({kMaxTopK, 2.0f}));
    std::string why;
    CHECK(!validateRetrievalConfig({0, 0.7f}, &why));
    CHECK(why.find("\"k\"") != std::string::npos);
    CHECK(!validateRetrievalConfig({kMaxTopK + 1, 0.7f}));
    CHECK(!validateRetrievalConfig({3, 0.0f}, &why));
    CHECK(why.find("maxDistance") != std::string::npos);
    CHECK(!validateRetrievalConfig({3, 2.0001f}));
    CHECK(!validateRetrievalConfig({3, std::nanf("")}));
    CHECK(validateRetrievalConfig({3, 0.5f, kMinContextWords}));
    CHECK(validateRetrievalConfig({3, 0.5f, kMaxContextWords}));
    CHECK(!validateRetrievalConfig({3, 0.5f, kMinContextWords - 1}, &why));
    CHECK(why.find("maxContextWords") != std::string::npos);
    CHECK(!validateRetrievalConfig({3, 0.5f, kMaxContextWords + 1}));
}

TEST(retrieval_config_from_env) {
    setEnv("VF_RAG_TOP_K", "");
    setEnv("VF_RAG_MAX_DISTANCE", "");
    setEnv("VF_RAG_MAX_CONTEXT_WORDS", "");
    RetrievalConfig d = retrievalConfigFromEnv();
    CHECK_EQ(d.k, 3);
    CHECK_EQ(d.maxDistance, 0.5f);
    CHECK_EQ(d.maxContextWords, 1500);

    setEnv("VF_RAG_TOP_K", "5");
    setEnv("VF_RAG_MAX_DISTANCE", "0.55");
    RetrievalConfig c = retrievalConfigFromEnv();
    CHECK_EQ(c.k, 5);
    CHECK_EQ(c.maxDistance, 0.55f);
    CHECK_EQ(c.maxContextWords, 1500);

    setEnv("VF_RAG_MAX_CONTEXT_WORDS", "800");
    CHECK_EQ(retrievalConfigFromEnv().maxContextWords, 800);
    for (const char* bad : {"50", "99999", "1.5e3x", "lots"}) {
        setEnv("VF_RAG_MAX_CONTEXT_WORDS", bad);
        std::string log = captureLog([&] { c = retrievalConfigFromEnv(); });
        CHECK_EQ(c.maxContextWords, 1500);
        CHECK_EQ(c.k, 3);                // any invalid value: all defaults
        CHECK(log.find("ignored") != std::string::npos);
    }
    setEnv("VF_RAG_MAX_CONTEXT_WORDS", "");

    for (auto [k, dist] : {std::pair<const char*, const char*>{"0", "0.5"}, {"5", "abc"}, {"5", "3"}, {"x", "0.5"}}) {
        setEnv("VF_RAG_TOP_K", k);
        setEnv("VF_RAG_MAX_DISTANCE", dist);
        std::string log = captureLog([&] { c = retrievalConfigFromEnv(); });
        CHECK_EQ(c.k, 3);                // any invalid value: all defaults
        CHECK_EQ(c.maxDistance, 0.5f);
        CHECK(log.find("ignored") != std::string::npos);
    }
    setEnv("VF_RAG_TOP_K", "");
    setEnv("VF_RAG_MAX_DISTANCE", "");
    setEnv("VF_RAG_MAX_CONTEXT_WORDS", "");
}
