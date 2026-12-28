#include "ollama_client.h"
#include "json_utils.h"
#include "logger.h"

#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

// Parse {"embedding":[...]} from Ollama /api/embeddings response
std::vector<float> OllamaClient::parseEmbedding(const std::string& body) {
    Json j = Json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) return {};
    std::vector<float> emb;
    if (getFloatArray(j, "embedding", emb) != FieldStatus::Ok) return {};
    return emb;
}

std::string OllamaClient::describeHttpError(const httplib::Response& res) {
    std::string detail = res.body.substr(0, 200);
    Json j = Json::parse(res.body, nullptr, false);
    std::string msg;
    if (j.is_object() && getString(j, "error", msg) == FieldStatus::Ok)
        detail = msg;   // Ollama sends {"error":"model 'x' not found, try pulling it first"}
    return "Ollama returned HTTP " + std::to_string(res.status) + ": " + detail;
}

OllamaClient::OllamaClient(const std::string& h, int p)
    : host(h), port(p) {}

bool OllamaClient::isAvailable() {
    httplib::Client cli(host, port);
    cli.set_connection_timeout(2, 0);
    auto res = cli.Get("/api/tags");
    return res && res->status == 200;
}

// Returns empty vector on failure; `error` (optional) receives the reason.
std::vector<float> OllamaClient::embed(const std::string& text, std::string* error) {
    const int maxAttempts = 3;
    const std::string body = dumpJson(Json{{"model", embedModel}, {"prompt", text}});
    std::string reason;

    for (int attempt = 1; attempt <= maxAttempts; attempt++) {
        httplib::Client cli(host, port);
        cli.set_connection_timeout(3, 0);
        cli.set_read_timeout(60, 0);   // first request after Ollama starts includes model load

        auto res = cli.Post("/api/embeddings", body, "application/json");
        bool retryable = true;

        if (!res) {
            reason = "cannot reach Ollama at " + host + ":" + std::to_string(port)
                   + " (" + httplib::to_string(res.error()) + ")";
        } else if (res->status != 200) {
            reason = describeHttpError(*res);
            retryable = res->status >= 500;   // 4xx (e.g. model not pulled) won't fix itself
        } else {
            auto emb = parseEmbedding(res->body);
            if (!emb.empty()) return emb;
            reason = "Ollama response had no valid embedding";
            retryable = false;
        }

        LOG_WARN("Ollama", "embed attempt " << attempt << "/" << maxAttempts << " failed: " << reason);

        if (!retryable || attempt == maxAttempts) break;
        std::this_thread::sleep_for(std::chrono::seconds(attempt));   // 1s, 2s
    }

    if (error) *error = reason;
    return {};
}

std::string OllamaClient::generate(const std::string& prompt, std::string* error) {
    httplib::Client cli(host, port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(180, 0);   // LLMs can be slow
    Json req{{"model", genModel}, {"prompt", prompt}, {"stream", false}};
    if (genTemperature || genSeed) {
        Json options = Json::object();
        if (genTemperature) options["temperature"] = *genTemperature;
        if (genSeed) options["seed"] = *genSeed;
        req["options"] = options;
    }
    const std::string body = dumpJson(req);

    std::string reason;
    auto res = cli.Post("/api/generate", body, "application/json");
    if (!res) {
        reason = "cannot reach Ollama at " + host + ":" + std::to_string(port)
               + " (" + httplib::to_string(res.error()) + ")";
    } else if (res->status != 200) {
        reason = describeHttpError(*res);
    } else {
        Json j = Json::parse(res->body, nullptr, false);
        std::string text;
        if (j.is_object() && getString(j, "response", text) == FieldStatus::Ok)
            return text;
        reason = "Ollama response had no \"response\" text";
    }

    LOG_WARN("Ollama", "generate failed: " << reason);
    if (error) {
        *error = reason;
        return "";
    }
    return "ERROR: " + reason;
}

// "name" matches "name" and "name:latest" (Ollama's default tag).
static bool modelMatches(const std::string& wanted, const std::string& installed) {
    if (installed == wanted)
        return true;
    if (wanted.find(':') != std::string::npos)
        return false;
    return installed == wanted + ":latest";
}

OllamaHealth OllamaClient::health() {
    OllamaHealth h;
    httplib::Client cli(host, port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(2, 0);

    auto t0 = std::chrono::steady_clock::now();
    auto res = cli.Get("/api/tags");
    h.latencyMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();

    if (!res) {
        h.error = "cannot reach Ollama at " + host + ":" + std::to_string(port) +
                  " (" + httplib::to_string(res.error()) + ")";
        return h;
    }
    if (res->status != 200) {
        h.error = describeHttpError(*res);
        return h;
    }
    Json j = Json::parse(res->body, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object() || !j.contains("models") || !j["models"].is_array()) {
        h.error = "unexpected /api/tags response from Ollama";
        return h;
    }
    h.reachable = true;
    for (const auto& m : j["models"]) {
        std::string name;
        if (!m.is_object() || getString(m, "name", name) != FieldStatus::Ok)
            continue;
        h.models.push_back(name);
        h.embedModelInstalled = h.embedModelInstalled || modelMatches(embedModel, name);
        h.genModelInstalled = h.genModelInstalled || modelMatches(genModel, name);
    }
    return h;
}
