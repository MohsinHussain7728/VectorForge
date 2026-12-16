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
    int dims)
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
