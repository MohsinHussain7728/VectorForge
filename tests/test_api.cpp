// API tests: the real route handlers running in-process on a random port,
// backed by a temp SQLite file and a mock Ollama server.

#include "test_framework.h"

#include "demo_routes.h"
#include "document_db.h"
#include "document_routes.h"
#include "httplib.h"
#include "json_utils.h"
#include "logger.h"
#include "ollama_client.h"
#include "server_routes.h"
#include "storage_manager.h"
#include "vector_db.h"

#include <sqlite3.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>

static const int DIMS = 16;

// ── Mock Ollama ─────────────────────────────────────────────────────
// Embedding = normalised letter frequencies (27 dims), so identical text
// gives distance 0 and searching for a document's own text finds it.
struct MockOllama {
    enum Mode { Ok, ModelMissing, FailFromSecondCall, OtherModelDims };
    std::atomic<int> mode{Ok}, calls{0};
    std::atomic<bool> generateFails{false};
    std::mutex mu;
    std::string lastBody;
    std::string lastGenerateBody;
    std::string generateReply = "mock answer";   // what /api/generate answers
    std::string tagsBody = "{\"models\":[]}";   // what /api/tags answers
    httplib::Server svr;
    std::thread th;
    int port = 0;

    static std::string embedJson(const std::string& text) {
        std::vector<float> v(27, 0.0f);
        v[26] = 1.0f;
        for (unsigned char c : text)
            if (std::isalpha(c)) v[std::tolower(c) - 'a'] += 1.0f;
        std::string s = "{\"embedding\":[";
        for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
        return s + "]}";
    }

    MockOllama() {
        svr.Get("/api/tags", [this](const httplib::Request&, httplib::Response& res) {
            std::lock_guard<std::mutex> lk(mu);
            res.set_content(tagsBody, "application/json");
        });
        svr.Post("/api/embeddings", [this](const httplib::Request& req, httplib::Response& res) {
            int n = ++calls;
            { std::lock_guard<std::mutex> lk(mu); lastBody = req.body; }
            if (mode == ModelMissing || (mode == FailFromSecondCall && n >= 2)) {
                res.status = mode == ModelMissing ? 404 : 500;
                res.set_content("{\"error\":\"mock failure\"}", "application/json");
                return;
            }
            if (mode == OtherModelDims) {   // as if the embedding model had been switched
                res.set_content("{\"embedding\":[0.1,0.2,0.3,0.4,0.5]}", "application/json");
                return;
            }
            res.set_content(embedJson(Json::parse(req.body)["prompt"].get<std::string>()), "application/json");
        });
        svr.Post("/api/generate", [this](const httplib::Request& req, httplib::Response& res) {
            { std::lock_guard<std::mutex> lk(mu); lastGenerateBody = req.body; }
            if (generateFails) {
                res.status = 500;
                res.set_content("{\"error\":\"llama runner crashed\"}", "application/json");
                return;
            }
            std::lock_guard<std::mutex> lk(mu);
            res.set_content(dumpJson(Json{{"response", generateReply}}), "application/json");
        });
        port = svr.bind_to_any_port("127.0.0.1");
        th = std::thread([this] { svr.listen_after_bind(); });
        svr.wait_until_ready();
    }
    ~MockOllama() { svr.stop(); th.join(); }
};

// ── Application under test ──────────────────────────────────────────
struct App {
    std::string dbPath = vt::tempDbPath("api");
    StorageManager storage;
    MockOllama mock;
    std::unique_ptr<VectorDB> db;
    std::unique_ptr<DocumentDB> docDB;
    std::unique_ptr<OllamaClient> ollama;
    httplib::Server svr;
    std::thread th;
    int port = 0;

    // ollamaPort = 0 -> use the mock; otherwise point at that port (e.g. a dead one).
    explicit App(int ollamaPort = 0, RetrievalConfig retrieval = RetrievalConfig()) {
        CHECK(storage.open(dbPath));
        CHECK(storage.initializeSchema());
        db = std::make_unique<VectorDB>(DIMS, &storage);
        docDB = std::make_unique<DocumentDB>(&storage);
        ollama = std::make_unique<OllamaClient>("127.0.0.1", ollamaPort ? ollamaPort : mock.port);
        registerDemoRoutes(svr, *db, DIMS);
        registerDocumentRoutes(svr, *docDB, *ollama, ChunkConfig(), retrieval);
        registerServerRoutes(svr, *db, *docDB, *ollama, DIMS, &storage);
        port = svr.bind_to_any_port("127.0.0.1");
        th = std::thread([this] { svr.listen_after_bind(); });
        svr.wait_until_ready();
    }
    ~App() {
        svr.stop();
        th.join();
        docDB.reset();
        db.reset();
        storage.close();
        vt::removeFile(dbPath);
    }

    httplib::Client client() {
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(60, 0);
        return c;
    }
    httplib::Result post(const std::string& path, const std::string& body) {
        return client().Post(path, body, "application/json");
    }
    httplib::Result get(const std::string& path) { return client().Get(path); }
    httplib::Result del(const std::string& path) { return client().Delete(path); }
};

static std::string vec16(float base) {
    std::string s;
    for (int i = 0; i < DIMS; i++) s += (i ? "," : "") + std::to_string(base + 0.01f * i);
    return s;
}

static std::string insertBody(const std::string& meta, float base) {
    return "{\"metadata\":\"" + meta + "\",\"category\":\"t\",\"embedding\":[" + vec16(base) + "]}";
}

static bool has(const httplib::Result& r, const std::string& s) {
    return r && r->body.find(s) != std::string::npos;
}

// ── Server routes ───────────────────────────────────────────────────

TEST(api_status_reports_counts_and_ollama) {
    App app;
    auto r = app.get("/status");
    CHECK(r && r->status == 200);
    CHECK(has(r, "\"ollamaAvailable\":true"));
    CHECK(has(r, "\"docCount\":0"));
    CHECK(has(r, "\"demoDims\":16"));
}

TEST(api_options_preflight_returns_204_with_cors) {
    App app;
    auto r = app.client().Options("/doc/insert");
    CHECK(r && r->status == 204);
    CHECK_EQ(r->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
}

// ── Demo vector routes ──────────────────────────────────────────────

TEST(api_vector_insert_search_items_delete_flow) {
    App app;
    auto r = app.post("/insert", insertBody("first", 0.1f));
    CHECK(r && r->status == 200);
    CHECK_EQ(Json::parse(r->body)["id"].get<int>(), 1);
    app.post("/insert", insertBody("second", -0.5f));

    for (std::string algo : {"bruteforce", "kdtree", "hnsw"}) {
        auto s = app.get("/search?v=" + vec16(0.1f) + "&k=1&metric=euclidean&algo=" + algo);
        CHECK(s && s->status == 200);
        CHECK(has(s, "\"metadata\":\"first\""));
        CHECK(has(s, "\"algo\":\"" + algo + "\""));
    }
    CHECK(has(app.get("/items"), "\"second\""));
    CHECK(has(app.del("/delete/1"), "\"ok\":true"));
    CHECK(!has(app.get("/items"), "\"first\""));
}

TEST(api_benchmark_and_hnsw_info) {
    App app;
    for (int i = 0; i < 12; i++) app.post("/insert", insertBody("v" + std::to_string(i), 0.05f * i));
    auto b = app.get("/benchmark?v=" + vec16(0.2f) + "&k=3");
    CHECK(b && b->status == 200);
    CHECK(has(b, "\"itemCount\":12"));
    auto h = app.get("/hnsw-info");
    CHECK(h && h->status == 200);
    CHECK(has(h, "\"nodeCount\":12"));
}

TEST(api_vector_invalid_input_is_rejected_without_storing) {
    App app;
    CHECK(has(app.post("/insert", "{\"metadata\":\"m\",\"embedding\":[1,2,3]}"), "error"));   // wrong dims
    CHECK(has(app.post("/insert", "not json"), "error"));
    CHECK(has(app.get("/search?v=1,2,3"), "error"));
    CHECK(has(app.get("/stats"), "\"count\":0"));
}

TEST(api_vector_insert_invalid_body_returns_400) {
    App app;
    const std::string v = vec16(0.1f);
    for (std::string body : {
             std::string("{\"metadata\":\"m\",\"embedding\":[1,2,3]}"),                 // wrong dims
             std::string("not json"),
             std::string("{\"embedding\":[" + v + "]}"),                                 // no metadata
             std::string("{\"metadata\":\"\",\"embedding\":[" + v + "]}"),               // empty metadata
             std::string("{\"metadata\":\"m\"}"),                                        // no embedding
             std::string("{\"metadata\":\"m\",\"embedding\":[\"x\"," + v + "]}"),        // non-numeric
             std::string("{\"metadata\":\"m\",\"embedding\":[1e999," + vec16(0.1f).substr(v.find(',') + 1) + "]}"),  // overflow
         }) {
        auto r = app.post("/insert", body);
        CHECK(r);
        if (r->status != 400) throw vt::Failure{"expected 400 for body " + body + ", got " + std::to_string(r->status)};
        CHECK(has(r, "\"error\""));
    }
    CHECK(has(app.get("/stats"), "\"count\":0"));
}

TEST(api_vector_insert_wrong_dims_message_names_both_sizes) {
    App app;
    CHECK(has(app.post("/insert", "{\"metadata\":\"m\",\"embedding\":[1,2,3]}"), "need 16D embedding, got 3D"));
}

TEST(api_search_and_benchmark_invalid_params_return_400) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    const std::string v = "v=" + vec16(0.1f);
    for (std::string path : {"/search", "/benchmark"})
        for (std::string q : {
                 std::string(""),                          // no v
                 std::string("v=1,2,3"),                   // wrong dims
                 std::string("v=1,x,3"),                   // not numbers
                 std::string("v=nan," + vec16(0).substr(vec16(0).find(',') + 1)),
                 v + "&k=0", v + "&k=-1", v + "&k=1001", v + "&k=abc", v + "&k=2.5",
                 v + "&metric=hamming",
             }) {
            auto r = app.get(path + "?" + q);
            CHECK(r);
            if (r->status != 400)
                throw vt::Failure{"expected 400 for " + path + "?" + q + ", got " + std::to_string(r->status)};
        }
    CHECK_EQ(app.get("/search?" + v + "&algo=annoy")->status, 400);
    CHECK(has(app.get("/search?" + v + "&metric=hamming"), "cosine, euclidean, manhattan"));
}

TEST(api_search_valid_params_and_defaults_return_200) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    const std::string v = "v=" + vec16(0.1f);
    for (std::string q : {v, v + "&k=1", v + "&k=1000", v + "&metric=manhattan&algo=kdtree"}) {
        auto r = app.get("/search?" + q);
        CHECK(r && r->status == 200);
        CHECK(has(r, "\"metadata\":\"a\""));
    }
    CHECK(has(app.get("/search?" + v), "\"algo\":\"hnsw\",\"metric\":\"cosine\""));   // defaults
}

TEST(api_delete_vector_status_codes) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    CHECK_EQ(app.del("/delete/42")->status, 404);
    CHECK(has(app.del("/delete/42"), "vector 42 not found"));
    CHECK_EQ(app.del("/delete/99999999999999")->status, 400);   // used to be 500 (std::stoi overflow)
    CHECK_EQ(app.del("/delete/1")->status, 200);
    CHECK_EQ(app.del("/delete/1")->status, 404);                // already gone
}

TEST(api_delete_vector_storage_failure_returns_500_and_keeps_vector) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    sqlite3* h = nullptr;
    sqlite3_open(app.dbPath.c_str(), &h);
    sqlite3_exec(h, "DROP TABLE vectors;", nullptr, nullptr, nullptr);
    sqlite3_close(h);
    CHECK_EQ(app.del("/delete/1")->status, 500);
    CHECK(has(app.get("/stats"), "\"count\":1"));
}

TEST(api_unknown_route_returns_json_404) {
    App app;
    auto r = app.get("/nope");
    CHECK(r && r->status == 404);
    CHECK(has(r, "\"error\":\"not found: GET /nope\""));
    CHECK_EQ(r->get_header_value("Content-Type"), std::string("application/json"));
    CHECK_EQ(app.client().Put("/insert", "{}", "application/json")->status, 404);
}

// ── Document routes ─────────────────────────────────────────────────

TEST(api_doc_insert_list_search_ask_delete_flow) {
    App app;
    auto r = app.post("/doc/insert", R"({"title":"Volcano","text":"magma lava eruption ash"})");
    CHECK(r && r->status == 200);
    CHECK(has(r, "\"ids\":[1]"));
    CHECK(has(r, "\"dims\":27"));
    app.post("/doc/insert", R"({"title":"Network","text":"tcp syn ack packet"})");

    auto l = app.get("/doc/list");
    CHECK(has(l, "\"title\":\"Volcano\"") && has(l, "\"title\":\"Network\""));

    auto s = app.post("/doc/search", R"({"question":"tcp syn ack packet","k":1})");
    CHECK(s && s->status == 200);
    CHECK(has(s, "\"title\":\"Network\""));
    CHECK(!has(s, "Volcano"));

    auto a = app.post("/doc/ask", R"({"question":"magma lava eruption ash","k":1})");
    CHECK(a && a->status == 200);
    CHECK(has(a, "\"answer\":\"mock answer\""));
    CHECK(has(a, "\"title\":\"Volcano\""));

    CHECK(has(app.del("/doc/delete/1"), "\"ok\":true"));
    CHECK(!has(app.get("/doc/list"), "Volcano"));
}

TEST(api_doc_long_text_is_chunked) {
    App app;
    std::string text;
    for (int i = 0; i < 600; i++) text += "word ";
    auto r = app.post("/doc/insert", "{\"title\":\"Long\",\"text\":\"" + text + "\"}");
    // Default 100/15 sentences; one 600-word "sentence" is cut into windows starting 0, 85, ... 510.
    CHECK(has(r, "\"chunks\":7"));
    CHECK(has(app.get("/doc/list"), "Long [7/7]"));
}

TEST(api_doc_invalid_input_returns_400_without_calling_ollama) {
    App app;
    for (std::string body : {"{\"title\":\"T\"}", "{\"text\":\"x\"}", "{}", "not json",
                             "{\"title\":\"T\",\"text\":\"   \\n\\t  \"}"}) {   // whitespace-only text
        auto r = app.post("/doc/insert", body);
        CHECK(r);
        if (r->status != 400) throw vt::Failure{"/doc/insert " + body + " -> " + std::to_string(r->status)};
    }
    CHECK(has(app.post("/doc/insert", R"({"title":"T"})"), "need title and text"));
    CHECK(has(app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"  \"}"), "contains no words"));

    for (std::string path : {"/doc/search", "/doc/ask"})
        for (std::string body : {"{}", "{\"question\":\"\"}", "{\"question\":\"   \"}",
                                 "{\"question\":\"q\",\"k\":0}", "{\"question\":\"q\",\"k\":51}",
                                 "{\"question\":\"q\",\"k\":\"3\"}", "{\"question\":\"q\",\"k\":2.5}"}) {
            auto r = app.post(path, body);
            CHECK(r);
            if (r->status != 400) throw vt::Failure{path + " " + body + " -> " + std::to_string(r->status)};
        }
    CHECK(has(app.post("/doc/search", R"({"question":"q","k":0})"), "from 1 to 50"));
    CHECK_EQ(app.mock.calls.load(), 0);   // Ollama never called for invalid input
    CHECK_EQ(app.docDB->size(), 0u);
}

TEST(api_doc_k_bounds_accepted) {
    App app;
    app.post("/doc/insert", R"({"title":"A","text":"alpha"})");
    CHECK_EQ(app.post("/doc/search", R"({"question":"alpha","k":1})")->status, 200);
    CHECK_EQ(app.post("/doc/search", R"({"question":"alpha","k":50})")->status, 200);
    CHECK_EQ(app.post("/doc/search", R"({"question":"alpha"})")->status, 200);   // default k
}

TEST(api_delete_document_status_codes) {
    App app;
    app.post("/doc/insert", R"({"title":"A","text":"alpha"})");
    CHECK_EQ(app.del("/doc/delete/9")->status, 404);
    CHECK(has(app.del("/doc/delete/9"), "document 9 not found"));
    CHECK_EQ(app.del("/doc/delete/99999999999999")->status, 400);
    CHECK_EQ(app.del("/doc/delete/1")->status, 200);
    CHECK_EQ(app.del("/doc/delete/1")->status, 404);
}

TEST(api_doc_ollama_model_missing_returns_503_with_reason) {
    App app;
    app.mock.mode = MockOllama::ModelMissing;
    auto r = app.post("/doc/insert", R"({"title":"T","text":"hello"})");
    CHECK(r && r->status == 503);
    CHECK(has(r, "HTTP 404"));
    CHECK_EQ(app.mock.calls.load(), 1);   // 4xx is not retried
    CHECK_EQ(app.docDB->size(), 0u);
    auto s = app.post("/doc/ask", R"({"question":"hello"})");
    CHECK(s && s->status == 503);
}

TEST(api_doc_ollama_failure_mid_document_stores_nothing) {
    App app;
    app.mock.mode = MockOllama::FailFromSecondCall;
    std::string text;
    for (int i = 0; i < 600; i++) text += "word ";
    auto r = app.post("/doc/insert", "{\"title\":\"Long\",\"text\":\"" + text +
                                     "\",\"chunkWords\":250,\"overlapWords\":30}");   // 3 chunks
    CHECK(r && r->status == 503);
    CHECK(has(r, "chunk 2/3"));
    CHECK_EQ(app.docDB->size(), 0u);
}

TEST(api_doc_ollama_offline_returns_503) {
    App app(1);   // port 1: nothing listens there, so the connection is refused
    auto r = app.post("/doc/search", R"({"question":"hello"})");
    CHECK(r && r->status == 503);
    CHECK(has(r, "cannot reach Ollama"));
    CHECK(has(app.get("/status"), "\"ollamaAvailable\":false"));
}

TEST(api_doc_survives_restart) {
    std::string path = vt::tempDbPath("restart");
    MockOllama mock;
    {
        StorageManager s;
        CHECK(s.open(path) && s.initializeSchema());
        DocumentDB d(&s);
        OllamaClient ol("127.0.0.1", mock.port);
        httplib::Server svr;
        registerDocumentRoutes(svr, d, ol);
        int port = svr.bind_to_any_port("127.0.0.1");
        std::thread th([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();
        httplib::Client c("127.0.0.1", port);
        CHECK(c.Post("/doc/insert", R"({"title":"Kept","text":"persist me"})", "application/json")->status == 200);
        svr.stop();
        th.join();
    }
    StorageManager s;
    CHECK(s.open(path) && s.initializeSchema());
    DocumentDB d(&s);
    d.loadFromStorage();
    CHECK_EQ(d.size(), 1u);
    CHECK_EQ(d.all()[0].title, std::string("Kept"));
    s.close();
    vt::removeFile(path);
}

TEST(api_doc_unicode_escape_in_request_is_decoded) {
    App app;
    app.post("/doc/insert", "{\"title\":\"caf\\u00e9\",\"text\":\"x\"}");   // literal \u escape on the wire
    CHECK(has(app.get("/doc/list"), "caf\xC3\xA9"));
}

TEST(api_doc_control_chars_sent_to_ollama_are_escaped) {
    App app;
    CHECK_EQ(app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"bell\\u0001here\"}")->status, 200);
    {
        std::lock_guard<std::mutex> lk(app.mock.mu);
        CHECK(app.mock.lastBody.find('\x01') == std::string::npos);
        CHECK(app.mock.lastBody.find("bell\\u0001here") != std::string::npos);
    }
    CHECK(has(app.get("/doc/list"), "bell\\u0001here"));   // and in our own JSON output
}

TEST(api_search_k_zero_or_negative_is_rejected_without_crash) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    for (std::string algo : {"kdtree", "bruteforce", "hnsw"})   // kdtree k=0 used to kill the server
        for (std::string k : {"0", "-1"}) {
            auto r = app.get("/search?v=" + vec16(0.1f) + "&k=" + k + "&algo=" + algo);
            CHECK(r);
            CHECK_EQ(r->status, 400);
        }
    CHECK(has(app.get("/stats"), "\"count\":1"));   // server still alive
}

TEST(api_vector_insert_storage_failure_returns_500_and_stores_nothing) {
    App app;
    sqlite3* h = nullptr;
    sqlite3_open(app.dbPath.c_str(), &h);
    sqlite3_exec(h, "DROP TABLE vectors;", nullptr, nullptr, nullptr);
    sqlite3_close(h);
    auto r = app.post("/insert", insertBody("a", 0.1f));
    CHECK(r && r->status == 500);
    CHECK(has(r, "failed to persist vector"));
    CHECK(has(app.get("/stats"), "\"count\":0"));
}

TEST(api_doc_embedding_dimension_change_returns_409) {
    App app;
    CHECK(app.post("/doc/insert", R"({"title":"A","text":"alpha"})")->status == 200);   // 27 dims
    app.mock.mode = MockOllama::OtherModelDims;                                         // now 5 dims
    auto r = app.post("/doc/insert", R"({"title":"B","text":"beta"})");
    CHECK(r && r->status == 409);
    CHECK(has(r, "returned 5 dims but stored documents use 27"));
    CHECK_EQ(app.docDB->size(), 1u);
    CHECK_EQ(app.post("/doc/search", R"({"question":"alpha"})")->status, 409);   // used to read out of bounds
    CHECK_EQ(app.post("/doc/ask", R"({"question":"alpha"})")->status, 409);
}

// ── Response contract (Task 4) ──────────────────────────────────────

// Every error must be exactly {"error": <non-empty string>, "code": <expected>}.
static void checkError(const httplib::Result& r, int status, const std::string& code, const std::string& what) {
    if (!r) throw vt::Failure{what + ": no response"};
    if (r->status != status)
        throw vt::Failure{what + ": status " + std::to_string(r->status) + ", want " + std::to_string(status) + " body " + r->body};
    if (r->get_header_value("Content-Type") != "application/json")
        throw vt::Failure{what + ": Content-Type " + r->get_header_value("Content-Type")};
    Json j = Json::parse(r->body, nullptr, false);
    if (!j.is_object() || j.size() != 2 || !j["error"].is_string() || j["error"].get<std::string>().empty() ||
        !j["code"].is_string())
        throw vt::Failure{what + ": not {error,code}: " + r->body};
    if (j["code"].get<std::string>() != code)
        throw vt::Failure{what + ": code " + j["code"].get<std::string>() + ", want " + code};
}

TEST(api_every_error_follows_the_contract) {
    App app;
    const std::string v = "v=" + vec16(0.1f);
    app.post("/insert", insertBody("a", 0.1f));
    app.post("/doc/insert", R"({"title":"A","text":"alpha"})");

    checkError(app.post("/insert", "{oops"), 400, "invalid_json", "insert malformed JSON");
    checkError(app.post("/insert", "[1]"), 400, "invalid_json", "insert array body");
    checkError(app.post("/insert", "{\"metadata\":5,\"embedding\":[" + vec16(0.1f) + "]}"), 400, "invalid_argument", "insert metadata number");
    checkError(app.post("/insert", "{\"metadata\":\"m\",\"category\":5,\"embedding\":[" + vec16(0.1f) + "]}"), 400, "invalid_argument", "insert category number");
    checkError(app.get("/search?v=1,2"), 400, "invalid_argument", "search dims");
    checkError(app.get("/benchmark?" + v + "&k=0"), 400, "invalid_argument", "benchmark k");
    checkError(app.del("/delete/99999999999999"), 400, "invalid_argument", "delete overflow");
    checkError(app.del("/delete/7"), 404, "not_found", "delete missing vector");
    checkError(app.post("/doc/insert", "{oops"), 400, "invalid_json", "doc insert malformed JSON");
    checkError(app.post("/doc/insert", R"({"title":123,"text":"x"})"), 400, "invalid_argument", "doc insert title number");
    checkError(app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"raw\x01" "ctrl\"}"), 400, "invalid_json", "raw control char");
    checkError(app.post("/doc/search", "{oops"), 400, "invalid_json", "doc search malformed");
    checkError(app.post("/doc/ask", R"({"question":"q","k":"3"})"), 400, "invalid_argument", "doc ask k string");
    checkError(app.del("/doc/delete/9"), 404, "not_found", "delete missing doc");
    checkError(app.get("/nope"), 404, "not_found", "unknown route");

    app.mock.mode = MockOllama::OtherModelDims;
    checkError(app.post("/doc/search", R"({"question":"alpha"})"), 409, "dimension_mismatch", "dims changed");
    app.mock.mode = MockOllama::ModelMissing;
    checkError(app.post("/doc/search", R"({"question":"alpha"})"), 503, "ollama_unavailable", "ollama 404");

    sqlite3* h = nullptr;
    sqlite3_open(app.dbPath.c_str(), &h);
    sqlite3_exec(h, "DROP TABLE vectors;", nullptr, nullptr, nullptr);
    sqlite3_close(h);
    checkError(app.post("/insert", insertBody("b", 0.2f)), 500, "storage_error", "storage failure");
}

TEST(api_doc_ask_generation_failure_returns_503) {
    App app;
    app.post("/doc/insert", R"({"title":"A","text":"alpha"})");
    app.mock.generateFails = true;   // used to return 200 with "ERROR: ..." as the answer
    auto r = app.post("/doc/ask", R"({"question":"alpha"})");
    checkError(r, 503, "ollama_unavailable", "generate failure");
    CHECK(has(r, "Answer generation failed: Ollama returned HTTP 500: llama runner crashed"));
}

TEST(api_ollama_error_message_is_extracted) {
    App app;
    app.mock.mode = MockOllama::ModelMissing;
    auto r = app.post("/doc/search", R"({"question":"x"})");
    CHECK(has(r, "Ollama returned HTTP 404: mock failure"));   // Ollama's own message, not raw JSON
}

TEST(api_success_responses_are_valid_json_with_expected_fields) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    app.post("/doc/insert", R"({"title":"café","text":"alpha beta"})");

    auto s = Json::parse(app.get("/search?v=" + vec16(0.1f) + "&k=1")->body);
    CHECK(s["results"].is_array() && s["results"][0]["distance"].is_number());
    CHECK(s["results"][0]["embedding"].size() == 16u);
    CHECK(s["latencyUs"].is_number_integer());

    auto st = Json::parse(app.get("/status")->body);
    for (const char* k : {"ollamaAvailable", "embedModel", "genModel", "docCount", "docDims", "demoDims", "demoCount"})
        CHECK(st.contains(k));
    CHECK(Json::parse(app.get("/stats")->body)["algorithms"].size() == 3u);
    CHECK(Json::parse(app.get("/items")->body).is_array());

    auto list = Json::parse(app.get("/doc/list")->body);
    CHECK(list.is_array() && list[0]["title"].get<std::string>() == "caf\xC3\xA9");

    auto a = Json::parse(app.post("/doc/ask", R"({"question":"alpha beta","k":1})")->body);
    CHECK(a["answer"].get<std::string>() == "mock answer");
    CHECK(a["contexts"][0]["distance"].is_number());
    CHECK(a["docCount"].get<int>() == 1);
}

TEST(api_doc_list_preview_does_not_split_utf8) {
    App app;
    std::string text(119, 'a');
    text += "\\u00e9 tail";   // é is bytes 119-120: straddles the 120-byte cut
    app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"" + text + "\"}");
    auto list = Json::parse(app.get("/doc/list")->body);   // would hold U+FFFD if split
    std::string preview = list[0]["preview"].get<std::string>();
    CHECK_EQ(preview, std::string(119, 'a') + "\xE2\x80\xA6");   // cut before é, then …
}

TEST(api_access_log_has_one_line_per_request) {
    App app;
    std::ostringstream buf;
    logger::setSink(&buf);
    app.get("/stats");
    app.get("/nope");
    // The log line is written after the response is sent: wait briefly for it.
    for (int i = 0; i < 100 && buf.str().find("GET /nope") == std::string::npos; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    logger::setSink(nullptr);
    std::string out = buf.str();
    CHECK(std::regex_search(out, std::regex(R"(INFO  \[HTTP\] GET /stats -> 200 \(\d+ ms\))")));
    CHECK(std::regex_search(out, std::regex(R"(WARN  \[HTTP\] GET /nope -> 404 \(\d+ ms\))")));
}

// ── Transactions (Task 5) ───────────────────────────────────────────

TEST(api_doc_insert_storage_failure_stores_no_chunks) {
    App app;
    sqlite3* h = nullptr;
    sqlite3_open(app.dbPath.c_str(), &h);   // make chunk 2 of 3 fail inside SQLite
    sqlite3_exec(h, "CREATE TRIGGER fail_doc BEFORE INSERT ON documents WHEN NEW.id = 2"
                    " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;", nullptr, nullptr, nullptr);
    sqlite3_close(h);

    std::string text;
    for (int i = 0; i < 600; i++) text += "word ";   // 3 chunks
    std::string body = "{\"title\":\"Long\",\"text\":\"" + text + "\",\"chunkWords\":250,\"overlapWords\":30}";

    auto r = app.post("/doc/insert", body);
    checkError(r, 500, "storage_error", "doc insert with failing chunk");
    CHECK(has(r, "none of its 3 chunk(s) were stored"));
    CHECK_EQ(Json::parse(app.get("/doc/list")->body).size(), 0u);   // chunk 1 not left behind

    sqlite3_open(app.dbPath.c_str(), &h);
    sqlite3_exec(h, "DROP TRIGGER fail_doc;", nullptr, nullptr, nullptr);
    sqlite3_close(h);
    auto ok = app.post("/doc/insert", body);
    CHECK(ok && ok->status == 200);
    CHECK(has(ok, "\"ids\":[1,2,3]"));
}

// ── Task 6: metadata, chunking, bulk operations, pagination, health ─

static std::string repeatWords(int n) {
    std::string s;
    for (int i = 0; i < n; i++) s += "word ";
    return s;
}

static Json body(const httplib::Result& r) {
    if (!r) throw vt::Failure{"no response"};
    return Json::parse(r->body);
}

static void rawSql(const std::string& path, const char* sql) {
    sqlite3* h = nullptr;
    sqlite3_open(path.c_str(), &h);
    int rc = sqlite3_exec(h, sql, nullptr, nullptr, nullptr);
    sqlite3_close(h);
    if (rc != SQLITE_OK) throw vt::Failure{std::string("rawSql failed: ") + sql};
}

TEST(api_doc_insert_chunk_strategy) {
    App app;
    std::string text;   // 6 sentences of 5 words
    for (int i = 0; i < 6; i++) text += (i ? " Item " : "Item ") + std::to_string(i) + " has five words.";
    auto r = app.post("/doc/insert", dumpJson(Json{{"title", "S"}, {"text", text}, {"chunkWords", 12},
                                                   {"overlapWords", 0}, {"chunkStrategy", "sentences"}}));
    CHECK_EQ(r->status, 200);
    Json j = body(r);
    CHECK_EQ(j["chunks"].get<int>(), 3);          // two whole sentences per chunk
    CHECK_EQ(j["chunkStrategy"].get<std::string>(), std::string("sentences"));
    Json list = body(app.get("/doc/list"));
    for (int i = 0; i < 3; i++) {
        CHECK_EQ(list[i]["words"].get<int>(), 10);   // two whole sentences each
        CHECK(list[i]["preview"].get<std::string>().rfind("Item " + std::to_string(2 * i) + " ", 0) == 0);
    }

    auto w = body(app.post("/doc/insert", dumpJson(Json{{"title", "W"}, {"text", text}, {"chunkWords", 12},
                                                        {"overlapWords", 0}, {"chunkStrategy", "words"}})));
    CHECK_EQ(w["chunks"].get<int>(), 3);          // 12-word windows cut sentences
    CHECK_EQ(w["chunkStrategy"].get<std::string>(), std::string("words"));

    CHECK_EQ(body(app.post("/doc/insert", "{\"title\":\"D\",\"text\":\"short\"}"))["chunkStrategy"].get<std::string>(),
             std::string(chunkStrategyName(ChunkConfig().strategy)));   // server default
    for (const char* bad : {"\"chapters\"", "\"Sentences\"", "\"\"", "3", "[\"words\"]"}) {
        std::string b = std::string("{\"title\":\"T\",\"text\":\"x y\",\"chunkStrategy\":") + bad + "}";
        checkError(app.post("/doc/insert", b), 400, "invalid_argument", b);
    }
}

TEST(api_doc_insert_custom_chunking) {
    App app;
    auto r = app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"" + repeatWords(60) +
                                     "\",\"chunkWords\":20,\"overlapWords\":5}");
    CHECK_EQ(r->status, 200);
    Json j = body(r);   // step 15: chunks start at words 0, 15, 30, 45
    CHECK_EQ(j["chunks"].get<int>(), 4);
    CHECK_EQ(j["docId"].get<int>(), 1);
    CHECK_EQ(j["chunkWords"].get<int>(), 20);
    CHECK_EQ(j["overlapWords"].get<int>(), 5);
    CHECK_EQ(dumpJson(j["ids"]), std::string("[1,2,3,4]"));

    auto d = body(app.post("/doc/insert", "{\"title\":\"U\",\"text\":\"" + repeatWords(600) + "\"}"));
    CHECK_EQ(d["chunks"].get<int>(), 7);           // server defaults 100/15
    CHECK_EQ(d["chunkWords"].get<int>(), 100);
    CHECK_EQ(d["overlapWords"].get<int>(), 15);
    CHECK_EQ(d["chunkStrategy"].get<std::string>(), std::string("sentences"));

    const std::string base = "{\"title\":\"T\",\"text\":\"some words here\"";
    checkError(app.post("/doc/insert", base + ",\"chunkWords\":5}"), 400, "invalid_argument", "chunk too small");
    checkError(app.post("/doc/insert", base + ",\"chunkWords\":1001}"), 400, "invalid_argument", "chunk too big");
    checkError(app.post("/doc/insert", base + ",\"chunkWords\":20,\"overlapWords\":11}"), 400, "invalid_argument", "overlap");
    checkError(app.post("/doc/insert", base + ",\"chunkWords\":\"20\"}"), 400, "invalid_argument", "string size");
    checkError(app.post("/doc/insert", base + ",\"overlapWords\":-1}"), 400, "invalid_argument", "negative overlap");
    checkError(app.post("/doc/insert", base + ",\"sourceType\":\"\"}"), 400, "invalid_argument", "empty sourceType");
    checkError(app.post("/doc/insert", base + ",\"sourceType\":7}"), 400, "invalid_argument", "numeric sourceType");
    checkError(app.post("/doc/insert", base + ",\"originalFile\":\"" + std::string(256, 'f') + "\"}"),
               400, "invalid_argument", "long originalFile");
    CHECK_EQ(app.docDB->size(), 11u);   // 4 + 7 chunks: the rejected requests stored nothing
}

TEST(api_doc_metadata_in_list_documents_and_search) {
    App app;
    CHECK_EQ(app.post("/doc/insert", "{\"title\":\"Notes\",\"text\":\"" + repeatWords(30) +
                                     "\",\"chunkWords\":20,\"overlapWords\":0,"
                                     "\"sourceType\":\"md\",\"originalFile\":\"notes.md\"}")->status, 200);
    CHECK_EQ(app.post("/doc/insert", "{\"title\":\"Plain\",\"text\":\"zebra quartz\"}")->status, 200);

    auto list = app.get("/doc/list");
    Json l = body(list);
    CHECK_EQ(l.size(), 3u);
    CHECK_EQ(l[1]["id"].get<int>(), 2);
    CHECK_EQ(l[1]["title"].get<std::string>(), std::string("Notes [2/2]"));   // legacy fields unchanged
    CHECK_EQ(l[1]["docId"].get<int>(), 1);
    CHECK_EQ(l[1]["docTitle"].get<std::string>(), std::string("Notes"));
    CHECK_EQ(l[1]["chunk"].get<int>(), 2);
    CHECK_EQ(l[1]["chunks"].get<int>(), 2);
    CHECK_EQ(l[1]["sourceType"].get<std::string>(), std::string("md"));
    CHECK_EQ(l[1]["originalFile"].get<std::string>(), std::string("notes.md"));
    CHECK(l[1]["createdAt"].is_string());
    CHECK_EQ(l[2]["sourceType"].get<std::string>(), std::string("text"));

    Json docs = body(app.get("/doc/documents"));
    CHECK_EQ(docs["total"].get<int>(), 2);
    CHECK_EQ(docs["limit"].get<int>(), 50);
    CHECK_EQ(docs["documents"][0]["title"].get<std::string>(), std::string("Notes"));
    CHECK_EQ(dumpJson(docs["documents"][0]["chunkIds"]), std::string("[1,2]"));
    CHECK_EQ(docs["documents"][1]["docId"].get<int>(), 3);

    Json s = body(app.post("/doc/search", "{\"question\":\"zebra quartz\",\"k\":1}"));
    CHECK_EQ(s["contexts"][0]["docId"].get<int>(), 3);
    CHECK_EQ(s["contexts"][0]["docTitle"].get<std::string>(), std::string("Plain"));
    Json a = body(app.post("/doc/ask", "{\"question\":\"zebra quartz\",\"k\":1}"));
    CHECK_EQ(a["contexts"][0]["docId"].get<int>(), 3);
}

TEST(api_counts) {
    App app;
    CHECK_EQ(body(app.get("/items/count"))["count"].get<int>(), 0);
    CHECK_EQ(dumpJson(body(app.get("/doc/count"))), std::string("{\"documents\":0,\"chunks\":0}"));
    app.post("/insert", insertBody("a", 0.1f));
    app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"" + repeatWords(30) + "\",\"chunkWords\":20,\"overlapWords\":0}");
    app.post("/doc/insert", "{\"title\":\"U\",\"text\":\"short\"}");
    CHECK_EQ(body(app.get("/items/count"))["count"].get<int>(), 1);
    CHECK_EQ(dumpJson(body(app.get("/doc/count"))), std::string("{\"documents\":2,\"chunks\":3}"));
}

TEST(api_pagination) {
    App app;
    std::string items;
    for (int i = 0; i < 5; i++) items += std::string(i ? "," : "") + insertBody("m" + std::to_string(i), 0.1f * i);
    CHECK_EQ(app.post("/bulk-insert", "{\"items\":[" + items + "]}")->status, 200);

    auto all = app.get("/items");
    CHECK_EQ(body(all).size(), 5u);   // no parameters: everything, as before
    CHECK_EQ(all->get_header_value("X-Total-Count"), std::string("5"));
    CHECK(all->get_header_value("Access-Control-Expose-Headers").find("X-Total-Count") != std::string::npos);

    auto page = app.get("/items?offset=1&limit=2");
    Json p = body(page);
    CHECK_EQ(p.size(), 2u);
    CHECK_EQ(p[0]["id"].get<int>(), 2);
    CHECK_EQ(p[1]["id"].get<int>(), 3);
    CHECK_EQ(page->get_header_value("X-Total-Count"), std::string("5"));
    CHECK_EQ(body(app.get("/items?offset=4"))[0]["id"].get<int>(), 5);
    CHECK_EQ(body(app.get("/items?offset=99")).size(), 0u);
    CHECK_EQ(body(app.get("/items?limit=1"))[0]["id"].get<int>(), 1);

    for (const char* q : {"limit=0", "limit=1001", "limit=x", "offset=-1", "offset=1.5", "limit="})
        checkError(app.get(std::string("/items?") + q), 400, "invalid_argument", q);

    for (int i = 0; i < 3; i++)
        app.post("/doc/insert", "{\"title\":\"D" + std::to_string(i) + "\",\"text\":\"text\"}");
    Json dl = body(app.get("/doc/list?offset=2&limit=5"));
    CHECK_EQ(dl.size(), 1u);
    CHECK_EQ(dl[0]["title"].get<std::string>(), std::string("D2"));
    Json dd = body(app.get("/doc/documents?offset=1&limit=1"));
    CHECK_EQ(dd["documents"].size(), 1u);
    CHECK_EQ(dd["documents"][0]["title"].get<std::string>(), std::string("D1"));
    CHECK_EQ(dd["total"].get<int>(), 3);
    checkError(app.get("/doc/documents?limit=0"), 400, "invalid_argument", "doc limit 0");
    checkError(app.get("/doc/list?offset=a"), 400, "invalid_argument", "doc offset a");
}

TEST(api_bulk_insert) {
    App app;
    auto r = app.post("/bulk-insert", "{\"items\":[" + insertBody("a", 0.1f) + "," + insertBody("b", 0.2f) + "]}");
    CHECK_EQ(r->status, 200);
    CHECK_EQ(dumpJson(body(r)), std::string("{\"ids\":[1,2],\"count\":2}"));
    CHECK(has(app.get("/search?v=" + vec16(0.2f) + "&k=1&metric=euclidean&algo=kdtree"), "\"metadata\":\"b\""));

    auto bad = app.post("/bulk-insert", "{\"items\":[" + insertBody("c", 0.3f) +
                                       ",{\"metadata\":\"d\",\"embedding\":[1,2]}]}");
    checkError(bad, 400, "invalid_argument", "bad item");
    CHECK(has(bad, "items[1]: need 16D embedding, got 2D; nothing was stored"));
    checkError(app.post("/bulk-insert", "{\"items\":[" + insertBody("c", 0.3f) + ",5]}"), 400, "invalid_argument", "non-object item");
    CHECK(has(app.post("/bulk-insert", "{\"items\":[{\"embedding\":[]}]}"), "items[0]: \\\"metadata\\\""));
    checkError(app.post("/bulk-insert", "{\"items\":[]}"), 400, "invalid_argument", "empty");
    checkError(app.post("/bulk-insert", "{\"items\":{}}"), 400, "invalid_argument", "object");
    checkError(app.post("/bulk-insert", "{}"), 400, "invalid_argument", "missing");
    std::string many;
    for (int i = 0; i < 1001; i++) many += std::string(i ? "," : "") + insertBody("x", 0.0f);
    checkError(app.post("/bulk-insert", "{\"items\":[" + many + "]}"), 400, "invalid_argument", "too many");
    CHECK_EQ(body(app.get("/items/count"))["count"].get<int>(), 2);

    rawSql(app.dbPath, "CREATE TRIGGER fail_vec BEFORE INSERT ON vectors WHEN NEW.id = 4"
                       " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;");
    auto fail = app.post("/bulk-insert", "{\"items\":[" + insertBody("c", 0.3f) + "," + insertBody("d", 0.4f) + "]}");
    checkError(fail, 500, "storage_error", "storage failure");
    CHECK(has(fail, "none of the 2 were stored"));
    CHECK_EQ(body(app.get("/items/count"))["count"].get<int>(), 2);
}

TEST(api_doc_bulk_delete) {
    App app;
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"" + repeatWords(30) + "\",\"chunkWords\":20,\"overlapWords\":0}");  // 1,2
    app.post("/doc/insert", "{\"title\":\"B\",\"text\":\"bee\"}");     // 3
    app.post("/doc/insert", "{\"title\":\"C\",\"text\":\"sea\"}");     // 4
    app.post("/doc/insert", "{\"title\":\"D\",\"text\":\"dee\"}");     // 5

    // something missing: 404, lists what is missing, deletes nothing
    auto miss = app.post("/doc/bulk-delete", "{\"ids\":[3,42],\"docIds\":[1,77]}");
    CHECK_EQ(miss->status, 404);
    Json m = body(miss);
    CHECK_EQ(m["code"].get<std::string>(), std::string("not_found"));
    CHECK_EQ(dumpJson(m["missingIds"]), std::string("[42]"));
    CHECK_EQ(dumpJson(m["missingDocIds"]), std::string("[77]"));
    CHECK_EQ(app.docDB->size(), 5u);

    auto ok = app.post("/doc/bulk-delete", "{\"ids\":[3,4],\"docIds\":[1]}");
    CHECK_EQ(ok->status, 200);
    CHECK_EQ(dumpJson(body(ok)), std::string("{\"deleted\":[1,2,3,4],\"count\":4}"));
    CHECK_EQ(dumpJson(body(app.get("/doc/count"))), std::string("{\"documents\":1,\"chunks\":1}"));
    CHECK_EQ(app.post("/doc/bulk-delete", "{\"ids\":[3]}")->status, 404);   // already gone

    for (const char* b : {"{}", "{\"ids\":[]}", "{\"ids\":[\"5\"]}", "{\"ids\":5}", "{\"docIds\":[1.5]}",
                          "{\"ids\":[], \"docIds\":[]}"})
        checkError(app.post("/doc/bulk-delete", b), 400, "invalid_argument", b);
    std::string many = "[";
    for (int i = 0; i < 1001; i++) many += std::string(i ? "," : "") + "5";
    checkError(app.post("/doc/bulk-delete", "{\"ids\":" + many + "]}"), 400, "invalid_argument", "too many");

    rawSql(app.dbPath, "CREATE TRIGGER no_del BEFORE DELETE ON documents"
                       " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;");
    checkError(app.post("/doc/bulk-delete", "{\"ids\":[5]}"), 500, "storage_error", "storage failure");
    CHECK_EQ(app.docDB->size(), 1u);
}

TEST(api_health) {
    App app;
    {
        std::lock_guard<std::mutex> lk(app.mock.mu);
        app.mock.tagsBody = "{\"models\":[{\"name\":\"nomic-embed-text:latest\"},{\"name\":\"llama3.2:latest\"}]}";
    }
    auto h = app.get("/health");
    CHECK_EQ(h->status, 200);
    Json j = body(h);
    CHECK_EQ(j["status"].get<std::string>(), std::string("ok"));
    CHECK(j["database"]["ok"].get<bool>());
    CHECK_EQ(j["database"]["journalMode"].get<std::string>(), std::string("wal"));
    CHECK(j["ollama"]["embedModel"]["installed"].get<bool>());
    CHECK_EQ(app.get("/health/ollama")->status, 200);
    CHECK_EQ(app.get("/health/db")->status, 200);
    CHECK(has(app.get("/health/db"), "\"status\":\"ok\""));

    {   // a different tag of the model does not count
        std::lock_guard<std::mutex> lk(app.mock.mu);
        app.mock.tagsBody = "{\"models\":[{\"name\":\"nomic-embed-text:latest\"},{\"name\":\"llama3.2:1b\"}]}";
    }
    auto o = app.get("/health/ollama");
    CHECK_EQ(o->status, 503);
    Json oj = body(o);
    CHECK_EQ(oj["status"].get<std::string>(), std::string("degraded"));
    CHECK_EQ(dumpJson(oj["missingModels"]), std::string("[\"llama3.2\"]"));
    CHECK(oj["reachable"].get<bool>());
    auto overall = app.get("/health");
    CHECK_EQ(overall->status, 200);   // Ollama problems only degrade the service
    CHECK(has(overall, "\"status\":\"degraded\""));

    rawSql(app.dbPath, "DROP TABLE vectors;");
    auto broken = app.get("/health");
    CHECK_EQ(broken->status, 503);
    CHECK(has(broken, "\"status\":\"unavailable\""));
    auto db = app.get("/health/db");
    CHECK_EQ(db->status, 503);
    CHECK(has(db, "no such table: vectors"));
}

TEST(api_health_ollama_offline) {
    App app(1);   // nothing listens on port 1
    auto o = app.get("/health/ollama");
    CHECK_EQ(o->status, 503);
    Json j = body(o);
    CHECK_EQ(j["status"].get<std::string>(), std::string("unavailable"));
    CHECK(!j["reachable"].get<bool>());
    CHECK(j["error"].get<std::string>().find("cannot reach Ollama") != std::string::npos);
    CHECK_EQ(app.get("/health")->status, 200);
}

// ── Sprint 5: generation options ────────────────────────────────────

TEST(ollama_generate_options_only_when_set) {
    MockOllama mock;
    OllamaClient c("127.0.0.1", mock.port);
    CHECK_EQ(c.generate("hi"), std::string("mock answer"));
    Json plain;
    { std::lock_guard<std::mutex> lk(mock.mu); plain = Json::parse(mock.lastGenerateBody); }
    CHECK(!plain.contains("options"));   // the server's request is unchanged

    c.genTemperature = 0.0;
    c.genSeed = 42;
    c.generate("hi");
    Json withOpts;
    { std::lock_guard<std::mutex> lk(mock.mu); withOpts = Json::parse(mock.lastGenerateBody); }
    CHECK_EQ(withOpts["options"]["temperature"].get<double>(), 0.0);
    CHECK(withOpts["options"]["seed"].is_number_integer());
    CHECK_EQ(withOpts["options"]["seed"].get<int>(), 42);
}

// ── Sprint 5: retrieval settings ────────────────────────────────────
// Mock embeddings are letter frequencies plus a constant: "aaaa" vs "zzzz"
// is cosine distance 1 - 1/17 = 0.94, so 0.5 or 0.7 separates them and 1.0 does not.

static std::vector<int> contextIds(const httplib::Result& r) {
    // Keep the parsed body alive: iterating Json::parse(...)["contexts"]
    // directly would read a destroyed temporary.
    Json parsed = Json::parse(r->body);
    std::vector<int> ids;
    for (const auto& c : parsed["contexts"]) ids.push_back(c["id"].get<int>());
    return ids;
}

TEST(api_doc_search_max_distance_per_request) {
    App app;
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"aaaa\"}");
    app.post("/doc/insert", "{\"title\":\"Z\",\"text\":\"zzzz\"}");

    auto def = app.post("/doc/search", "{\"question\":\"aaaa\"}");
    CHECK_EQ(dumpJson(Json(contextIds(def))), std::string("[1]"));   // default 0.5 drops Z
    Json d = Json::parse(def->body);
    CHECK_EQ(d["k"].get<int>(), 3);
    CHECK_EQ(d["maxDistance"].get<double>(), 0.5);

    auto wide = app.post("/doc/search", "{\"question\":\"aaaa\",\"maxDistance\":1}");
    CHECK_EQ(dumpJson(Json(contextIds(wide))), std::string("[1,2]"));
    CHECK_EQ(Json::parse(wide->body)["maxDistance"].get<double>(), 1.0);
    CHECK_EQ(dumpJson(Json(contextIds(app.post("/doc/search", "{\"question\":\"aaaa\",\"maxDistance\":2}")))), std::string("[1,2]"));
    CHECK_EQ(dumpJson(Json(contextIds(app.post("/doc/search", "{\"question\":\"aaaa\",\"maxDistance\":1,\"k\":1}")))), std::string("[1]"));
    CHECK(contextIds(app.post("/doc/search", "{\"question\":\"bbbb\",\"maxDistance\":0.01}")).empty());
    CHECK_EQ(dumpJson(Json(contextIds(app.post("/doc/search", "{\"question\":\"aaaa\",\"maxDistance\":0.7}")))), std::string("[1]"));

    auto ask = app.post("/doc/ask", "{\"question\":\"aaaa\",\"maxDistance\":1,\"k\":2}");
    CHECK_EQ(ask->status, 200);
    Json a = Json::parse(ask->body);
    CHECK_EQ(a["contexts"].size(), 2u);
    CHECK_EQ(a["k"].get<int>(), 2);
    CHECK_EQ(a["maxDistance"].get<double>(), 1.0);
}

TEST(api_doc_search_server_default_retrieval) {
    App app(0, RetrievalConfig{1, 1.0f});
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"aaaa\"}");
    app.post("/doc/insert", "{\"title\":\"Z\",\"text\":\"zzzz\"}");
    auto r = app.post("/doc/search", "{\"question\":\"zzzz\"}");
    CHECK_EQ(dumpJson(Json(contextIds(r))), std::string("[2]"));   // server default k=1
    CHECK_EQ(Json::parse(r->body)["k"].get<int>(), 1);
    CHECK_EQ(dumpJson(Json(contextIds(app.post("/doc/search", "{\"question\":\"zzzz\",\"k\":5}")))), std::string("[2,1]"));
}

TEST(api_doc_search_rejects_bad_retrieval_settings) {
    App app;
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"aaaa\"}");
    for (const char* extra : {"\"k\":0", "\"k\":51", "\"k\":\"3\"", "\"k\":2.5",
                              "\"maxDistance\":0", "\"maxDistance\":-0.5", "\"maxDistance\":2.01",
                              "\"maxDistance\":\"0.5\"", "\"maxDistance\":true", "\"maxDistance\":1e300",
                              "\"maxDistance\":[0.5]"}) {
        std::string body = std::string("{\"question\":\"aaaa\",") + extra + "}";
        checkError(app.post("/doc/search", body), 400, "invalid_argument", body);
        checkError(app.post("/doc/ask", body), 400, "invalid_argument", body);
    }
    CHECK(has(app.post("/doc/search", "{\"question\":\"a\",\"maxDistance\":3}"), "at most 2"));
    CHECK(has(app.post("/doc/search", "{\"question\":\"a\",\"k\":99}"), "from 1 to 50"));
    CHECK_EQ(app.post("/doc/search", "{\"question\":\"aaaa\",\"maxDistance\":null}")->status, 200);   // null = default
    for (const char* extra : {"\"maxContextWords\":99", "\"maxContextWords\":20001", "\"maxContextWords\":\"500\"",
                              "\"maxContextWords\":500.5"}) {
        std::string body = std::string("{\"question\":\"aaaa\",") + extra + "}";
        checkError(app.post("/doc/ask", body), 400, "invalid_argument", body);
    }
    CHECK(has(app.post("/doc/ask", "{\"question\":\"a\",\"maxContextWords\":5}"), "maxContextWords"));
}

static std::vector<int> contextDocIds(const httplib::Result& r) {
    Json parsed = Json::parse(r->body);
    std::vector<int> ids;
    for (const auto& c : parsed["contexts"]) ids.push_back(c["docId"].get<int>());
    return ids;
}

TEST(api_doc_search_and_ask_metadata_filter) {
    App app;
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"aaaa\",\"sourceType\":\"text\"}");        // docId 1
    app.post("/doc/insert", "{\"title\":\"AB\",\"text\":\"aaaa bbbb\",\"sourceType\":\"md\"}");   // docId 2
    app.post("/doc/insert", "{\"title\":\"Z\",\"text\":\"zzzz\",\"sourceType\":\"pdf\"}");         // docId 3

    auto all = app.post("/doc/search", "{\"question\":\"aaaa\"}");
    CHECK_EQ(dumpJson(Json(contextDocIds(all))), std::string("[1,2]"));
    CHECK(Json::parse(all->body)["filter"].is_null());

    auto byId = app.post("/doc/search", "{\"question\":\"aaaa\",\"filter\":{\"docIds\":[2,2]}}");
    CHECK_EQ(byId->status, 200);
    CHECK_EQ(dumpJson(Json(contextDocIds(byId))), std::string("[2]"));
    CHECK_EQ(dumpJson(Json::parse(byId->body)["filter"]), std::string("{\"docIds\":[2]}"));

    auto byType = app.post("/doc/search", "{\"question\":\"aaaa\",\"filter\":{\"sourceTypes\":[\"md\",\"pdf\"]}}");
    CHECK_EQ(dumpJson(Json(contextDocIds(byType))), std::string("[2]"));   // Z is too far
    CHECK_EQ(dumpJson(Json(contextDocIds(app.post("/doc/search",
                 "{\"question\":\"aaaa\",\"maxDistance\":1,\"filter\":{\"sourceTypes\":[\"md\",\"pdf\"]}}")))),
             std::string("[2,3]"));
    CHECK(contextDocIds(app.post("/doc/search", "{\"question\":\"aaaa\",\"filter\":{\"docIds\":[3]}}")).empty());
    CHECK(contextDocIds(app.post("/doc/search", "{\"question\":\"aaaa\",\"filter\":{\"sourceTypes\":[\"docx\"]}}")).empty());
    CHECK(contextDocIds(app.post("/doc/search",
              "{\"question\":\"aaaa\",\"filter\":{\"docIds\":[1],\"sourceTypes\":[\"md\"]}}")).empty());
    CHECK_EQ(app.post("/doc/search", "{\"question\":\"aaaa\",\"filter\":null}")->status, 200);

    auto ask = app.post("/doc/ask", "{\"question\":\"aaaa\",\"filter\":{\"docIds\":[2]}}");
    CHECK_EQ(ask->status, 200);
    Json a = Json::parse(ask->body);
    CHECK_EQ(dumpJson(Json(contextDocIds(ask))), std::string("[2]"));
    CHECK_EQ(dumpJson(a["filter"]), std::string("{\"docIds\":[2]}"));
    std::string prompt;
    { std::lock_guard<std::mutex> lk(app.mock.mu); prompt = Json::parse(app.mock.lastGenerateBody)["prompt"]; }
    CHECK(prompt.find("[1] AB") != std::string::npos);
    CHECK(prompt.find("\n[2] ") == std::string::npos);   // no second source
}

TEST(api_doc_filter_rejects_bad_input) {
    App app;
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"aaaa\"}");
    for (const char* filter : {"\"md\"", "[1]", "{\"docId\":[1]}", "{\"docIds\":[]}", "{\"docIds\":1}",
                               "{\"docIds\":[\"1\"]}", "{\"docIds\":[0]}", "{\"docIds\":[-2]}", "{\"docIds\":[1.5]}",
                               "{\"sourceTypes\":[]}", "{\"sourceTypes\":\"md\"}", "{\"sourceTypes\":[\"\"]}",
                               "{\"sourceTypes\":[1]}", "{\"sourceTypes\":[\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"]}"}) {
        std::string body = std::string("{\"question\":\"aaaa\",\"filter\":") + filter + "}";
        checkError(app.post("/doc/search", body), 400, "invalid_argument", body);
        checkError(app.post("/doc/ask", body), 400, "invalid_argument", body);
    }
    CHECK(has(app.post("/doc/search", "{\"question\":\"a\",\"filter\":{\"docId\":[1]}}"), "unknown filter field"));
    for (const char* path : {"/doc/search", "/doc/ask"}) {
        auto r = app.post(path, "{\"question\":\"aaaa\",\"filter\":{\"docIds\":[1,99]}}");
        checkError(r, 404, "not_found", path);
        CHECK(has(r, "docId 99"));
    }
    std::string many = "{\"question\":\"aaaa\",\"filter\":{\"docIds\":[";
    for (int i = 0; i < 1001; i++) many += (i ? ",1" : "1");
    checkError(app.post("/doc/search", many + "]}}"), 400, "invalid_argument", "1001 docIds");
}

TEST(api_doc_ask_sources_citations_and_duplicates) {
    App app;
    app.post("/doc/insert", "{\"title\":\"A\",\"text\":\"aaaa bbbb cccc dddd\"}");
    app.post("/doc/insert", "{\"title\":\"A copy\",\"text\":\"aaaa bbbb cccc dddd\"}");
    app.post("/doc/insert", "{\"title\":\"B\",\"text\":\"aaaa bbbb eeee\"}");
    { std::lock_guard<std::mutex> lk(app.mock.mu); app.mock.generateReply = "Fact [2], also [1][2]; see [7] and [0]."; }

    auto r = app.post("/doc/ask", "{\"question\":\"aaaa bbbb cccc dddd\",\"k\":2,\"maxDistance\":1}");
    CHECK_EQ(r->status, 200);
    Json a = Json::parse(r->body);
    // The original and the copy tie at distance 0: one is kept, the other
    // skipped, and B fills the second place.
    auto ids = contextIds(r);
    CHECK_EQ(ids.size(), size_t(2));
    CHECK(ids[0] == 1 || ids[0] == 2);
    CHECK_EQ(ids[1], 3);
    CHECK_EQ(a["contexts"][0]["source"].get<int>(), 1);
    CHECK_EQ(a["contexts"][1]["source"].get<int>(), 2);
    CHECK_EQ(dumpJson(a["citations"]), std::string("[2,1]"));       // [7] and [0] are not sources
    CHECK_EQ(a["context"]["duplicatesDropped"].get<int>(), 1);
    CHECK_EQ(a["context"]["words"].get<int>(), 7);
    CHECK_EQ(a["context"]["truncated"].get<bool>(), false);
    CHECK_EQ(a["maxContextWords"].get<int>(), 1500);

    // The prompt numbers the same sources the response lists.
    std::string prompt;
    { std::lock_guard<std::mutex> lk(app.mock.mu); prompt = Json::parse(app.mock.lastGenerateBody)["prompt"]; }
    CHECK(prompt.find("[1] A") != std::string::npos);
    CHECK(prompt.find("[2] B:") != std::string::npos);
    CHECK(prompt.find("[3]") == std::string::npos);

    // /doc/search drops the duplicate too.
    auto searched = contextIds(app.post("/doc/search", "{\"question\":\"aaaa bbbb cccc dddd\",\"k\":2,\"maxDistance\":1}"));
    CHECK_EQ(searched.size(), size_t(2));
    CHECK_EQ(searched[1], 3);

    // Nothing retrieved: no sources, no citations.
    auto none = app.post("/doc/ask", "{\"question\":\"zzzz\"}");
    Json n = Json::parse(none->body);
    CHECK(n["contexts"].empty());
    CHECK(n["citations"].empty());
}

TEST(api_doc_ask_context_word_budget) {
    App app;
    std::string longText;
    for (int i = 0; i < 150; i++) longText += (i ? " " : "") + std::string("aaaa");
    app.post("/doc/insert", dumpJson(Json{{"title", "Long"}, {"text", longText}, {"chunkWords", 250}}));   // one 150-word chunk
    app.post("/doc/insert", "{\"title\":\"Short\",\"text\":\"aaaa bbbb\"}");   // distance 0.28: ranked second

    auto r = app.post("/doc/ask", "{\"question\":\"aaaa\",\"maxContextWords\":100}");
    CHECK_EQ(r->status, 200);
    Json a = Json::parse(r->body);
    CHECK_EQ(a["maxContextWords"].get<int>(), 100);
    CHECK_EQ(a["contexts"].size(), 1u);                     // only the best chunk, cut to fit
    CHECK_EQ(a["context"]["words"].get<int>(), 100);
    CHECK_EQ(a["context"]["truncated"].get<bool>(), true);
    CHECK_EQ(a["context"]["droppedForBudget"].get<int>(), 1);

    auto all = Json::parse(app.post("/doc/ask", "{\"question\":\"aaaa\"}")->body);
    CHECK_EQ(all["contexts"].size(), 2u);
    CHECK_EQ(all["context"]["words"].get<int>(), 152);
}
