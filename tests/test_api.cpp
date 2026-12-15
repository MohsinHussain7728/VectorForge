// API tests: the real route handlers running in-process on a random port,
// backed by a temp SQLite file and a mock Ollama server.

#include "test_framework.h"

#include "demo_routes.h"
#include "document_db.h"
#include "document_routes.h"
#include "httplib.h"
#include "json_utils.h"
#include "ollama_client.h"
#include "server_routes.h"
#include "storage_manager.h"
#include "vector_db.h"

#include <sqlite3.h>

#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>

static const int DIMS = 16;

// ── Mock Ollama ─────────────────────────────────────────────────────
// Embedding = normalised letter frequencies (27 dims), so identical text
// gives distance 0 and searching for a document's own text finds it.
struct MockOllama {
    enum Mode { Ok, ModelMissing, FailFromSecondCall, OtherModelDims };
    std::atomic<int> mode{Ok}, calls{0};
    std::mutex mu;
    std::string lastBody;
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
        svr.Get("/api/tags", [](const httplib::Request&, httplib::Response& res) {
            res.set_content("{\"models\":[]}", "application/json");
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
            res.set_content(embedJson(extractStr(req.body, "prompt")), "application/json");
        });
        svr.Post("/api/generate", [](const httplib::Request&, httplib::Response& res) {
            res.set_content("{\"response\":\"mock answer\"}", "application/json");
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
    explicit App(int ollamaPort = 0) {
        CHECK(storage.open(dbPath));
        CHECK(storage.initializeSchema());
        db = std::make_unique<VectorDB>(DIMS, &storage);
        docDB = std::make_unique<DocumentDB>(&storage);
        ollama = std::make_unique<OllamaClient>("127.0.0.1", ollamaPort ? ollamaPort : mock.port);
        registerDemoRoutes(svr, *db, DIMS);
        registerDocumentRoutes(svr, *docDB, *ollama);
        registerServerRoutes(svr, *db, *docDB, *ollama, DIMS);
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
    int id = extractInt(r->body, "id", -1);
    CHECK_EQ(id, 1);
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

KNOWN_BUG(api_vector_invalid_input_returns_400,
          "validation errors are returned with HTTP 200") {
    App app;
    CHECK_EQ(app.post("/insert", "{\"metadata\":\"m\",\"embedding\":[1,2,3]}")->status, 400);
    CHECK_EQ(app.get("/search?v=1,2,3")->status, 400);
}

KNOWN_BUG(api_delete_missing_vector_returns_404,
          "deleting a missing id returns HTTP 200 {\"ok\":false}") {
    App app;
    CHECK_EQ(app.del("/delete/42")->status, 404);
}

KNOWN_BUG(api_delete_id_overflow_returns_400,
          "std::stoi throws on a huge id -> HTTP 500") {
    App app;
    CHECK_EQ(app.del("/delete/99999999999999")->status, 400);
}

KNOWN_BUG(api_search_negative_k_returns_400,
          "k<=0 is not validated: returns HTTP 200 with empty results") {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    auto r = app.get("/search?v=" + vec16(0.1f) + "&k=-1&algo=bruteforce");
    CHECK(r);
    CHECK_EQ(r->status, 400);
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
    CHECK(has(r, "\"chunks\":3"));
    CHECK(has(app.get("/doc/list"), "Long [3/3]"));
}

TEST(api_doc_missing_fields_rejected) {
    App app;
    CHECK(has(app.post("/doc/insert", R"({"title":"T"})"), "need title and text"));
    CHECK(has(app.post("/doc/search", R"({"k":3})"), "need question"));
    CHECK(has(app.post("/doc/ask", "{}"), "need question"));
    CHECK_EQ(app.mock.calls.load(), 0);   // Ollama never called
}

KNOWN_BUG(api_doc_missing_fields_return_400,
          "validation errors are returned with HTTP 200") {
    App app;
    CHECK_EQ(app.post("/doc/insert", R"({"title":"T"})")->status, 400);
    CHECK_EQ(app.post("/doc/search", "{}")->status, 400);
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
    auto r = app.post("/doc/insert", "{\"title\":\"Long\",\"text\":\"" + text + "\"}");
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

KNOWN_BUG(api_doc_unicode_escape_in_request_is_decoded,
          "\\uXXXX in request JSON is stored literally (e.g. 'cafu00e9')") {
    App app;
    app.post("/doc/insert", "{\"title\":\"caf\\u00e9\",\"text\":\"x\"}");   // literal \u escape on the wire
    CHECK(has(app.get("/doc/list"), "caf\xC3\xA9"));
}

KNOWN_BUG(api_doc_control_chars_sent_to_ollama_are_escaped,
          "OllamaClient::esc only escapes \\n \\r \\t: other control chars make invalid JSON") {
    App app;
    app.post("/doc/insert", "{\"title\":\"T\",\"text\":\"bell\x01here\"}");
    std::lock_guard<std::mutex> lk(app.mock.mu);
    CHECK(app.mock.lastBody.find('\x01') == std::string::npos);
}

TEST(api_search_k_zero_or_negative_does_not_crash) {
    App app;
    app.post("/insert", insertBody("a", 0.1f));
    for (std::string algo : {"kdtree", "bruteforce", "hnsw"})   // kdtree k=0 used to kill the server
        for (std::string k : {"0", "-1"}) {
            auto r = app.get("/search?v=" + vec16(0.1f) + "&k=" + k + "&algo=" + algo);
            CHECK(r);
            CHECK(r->status != 500);
            CHECK(has(r, "\"results\":[]"));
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
