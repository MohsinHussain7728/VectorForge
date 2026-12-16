#include "server_routes.h"

#include "json_utils.h"
#include "logger.h"

#include <chrono>
#include <exception>
#include <fstream>

namespace {

// httplib handles a request on one thread from routing to logging, so a
// thread_local start time is enough to measure each request.
thread_local std::chrono::steady_clock::time_point tRequestStart;

const char* codeForStatus(int status) {
    switch (status) {
        case 400: return err::InvalidArgument;
        case 404: return err::NotFound;
        case 405: return err::MethodNotAllowed;
        case 503: return err::OllamaError;
        default:  return status >= 500 ? err::Internal : err::InvalidArgument;
    }
}

} // namespace

void registerServerRoutes(
    httplib::Server &svr,
    VectorDB &db,
    DocumentDB &docDB,
    OllamaClient &ollama,
    int dims,
    StorageManager *storage)
{
    // ── cross-cutting behaviour ─────────────────────────────────────

    svr.set_pre_routing_handler([](const httplib::Request &, httplib::Response &) {
        tRequestStart = std::chrono::steady_clock::now();
        return httplib::Server::HandlerResponse::Unhandled;   // continue to normal routing
    });

    // Access log: one line per request; 4xx at WARN, 5xx at ERROR.
    svr.set_logger([](const httplib::Request &req, const httplib::Response &res) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - tRequestStart).count();
        LogLevel lvl = res.status >= 500 ? LogLevel::Error
                     : res.status >= 400 ? LogLevel::Warn
                                         : LogLevel::Info;
        VF_LOG(lvl, "HTTP", req.method << " " << req.path << " -> " << res.status << " (" << ms << " ms)");
    });

    // Any 4xx/5xx without a body (unknown route, wrong method, ...) gets the
    // standard JSON error. httplib calls this for every error status, so
    // responses that already carry an error body are left untouched.
    svr.set_error_handler([](const httplib::Request &req, httplib::Response &res) {
        if (!res.body.empty())
            return httplib::Server::HandlerResponse::Unhandled;
        cors(res);
        std::string msg = res.status == 404
            ? "not found: " + req.method + " " + req.path
            : httplib::status_message(res.status);
        sendError(res, res.status, codeForStatus(res.status), msg);
        return httplib::Server::HandlerResponse::Handled;
    });

    // An exception escaping a handler becomes a JSON 500 instead of an empty one.
    svr.set_exception_handler([](const httplib::Request &req, httplib::Response &res, std::exception_ptr ep) {
        std::string what = "unknown error";
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception &e) {
            what = e.what();
        } catch (...) {
        }
        LOG_ERROR("Server", "unhandled exception in " << req.method << " " << req.path << ": " << what);
        cors(res);
        sendError(res, 500, err::Internal, "internal error: " + what);
    });

    // CORS preflight
    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        cors(res); res.status = 204;
    });

    // ── endpoints ───────────────────────────────────────────────────

    // GET /status
    svr.Get("/status", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        sendJson(res, {{"ollamaAvailable", ollama.isAvailable()},
                       {"embedModel", ollama.embedModel},
                       {"genModel", ollama.genModel},
                       {"docCount", docDB.size()},
                       {"docDims", docDB.getDims()},
                       {"demoDims", dims},
                       {"demoCount", db.size()}}); });

    // ── health ──────────────────────────────────────────────────────
    // 200 when usable, 503 when not. The body is a health report (not the
    // error contract): {"status": "ok" | "degraded" | "unavailable", ...}.

    auto dbReport = [storage]() {
        StorageHealth h;
        if (storage)
            h = storage->health();
        else
            h.error = "no database configured";
        Json j = {{"ok", h.ok},
                  {"journalMode", h.journalMode},
                  {"vectorRows", h.vectorRows},
                  {"documentRows", h.documentRows}};
        if (!h.ok)
            j["error"] = h.error;
        return j;
    };

    auto ollamaReport = [&ollama]() {
        OllamaHealth h = ollama.health();
        Json missing = Json::array();
        if (h.reachable && !h.embedModelInstalled) missing.push_back(ollama.embedModel);
        if (h.reachable && !h.genModelInstalled) missing.push_back(ollama.genModel);
        Json j = {{"ok", h.ok()},
                  {"reachable", h.reachable},
                  {"latencyMs", h.latencyMs},
                  {"embedModel", {{"name", ollama.embedModel}, {"installed", h.embedModelInstalled}}},
                  {"genModel", {{"name", ollama.genModel}, {"installed", h.genModelInstalled}}},
                  {"missingModels", missing}};
        if (!h.reachable)
            j["error"] = h.error;
        else if (!missing.empty())
            j["error"] = "model(s) not installed; run 'ollama pull <name>'";
        return j;
    };

    // GET /health/db
    svr.Get("/health/db", [dbReport](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        Json r = dbReport();
        bool ok = r["ok"].get<bool>();
        Json body = {{"status", ok ? "ok" : "unavailable"}};
        body.update(r);
        sendJson(res, body, ok ? 200 : 503); });

    // GET /health/ollama
    svr.Get("/health/ollama", [ollamaReport](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        Json r = ollamaReport();
        bool ok = r["ok"].get<bool>();
        Json body = {{"status", ok ? "ok" : r["reachable"].get<bool>() ? "degraded" : "unavailable"}};
        body.update(r);
        sendJson(res, body, ok ? 200 : 503); });

    // GET /health  -> 503 only if the database is unusable; Ollama problems
    // only disable documents/RAG, so they make the service "degraded" (200).
    svr.Get("/health", [&, dbReport, ollamaReport](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        Json dbr = dbReport(), olr = ollamaReport();
        bool dbOk = dbr["ok"].get<bool>(), olOk = olr["ok"].get<bool>();
        const char *status = !dbOk ? "unavailable" : !olOk ? "degraded" : "ok";
        sendJson(res, {{"status", status},
                       {"database", dbr},
                       {"ollama", olr},
                       {"vectors", db.size()},
                       {"documents", docDB.documentCount()},
                       {"documentChunks", docDB.size()}},
                 dbOk ? 200 : 503); });

    // GET /stats
    svr.Get("/stats", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        sendJson(res, {{"count", db.size()},
                       {"dims", dims},
                       {"algorithms", {"bruteforce", "kdtree", "hnsw"}},
                       {"metrics", {"euclidean", "cosine", "manhattan"}}}); });

    // Serve index.html
    svr.Get("/", [](const httplib::Request &, httplib::Response &res)
            {
        std::ifstream f("index.html");
        if (!f.is_open()) {
            sendError(res, 404, err::NotFound, "index.html not found in the working directory");
            return;
        }
        res.set_content(
            std::string(std::istreambuf_iterator<char>(f),
                        std::istreambuf_iterator<char>()),
            "text/html"); });
}
