#include "ollama_client.h"
#include "json_utils.h"

#include <string>
#include <vector>
#include <cstddef>
#include <iostream>
#include <thread>
#include <chrono>



// Escape a string for embedding inside a JSON string literal
std::string OllamaClient::esc(const std::string& s) {
        std::string o;
        for (char c : s) {
            if      (c == '"')  o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else                o += c;
        }
        return o;
    }

// Parse {"embedding":[...]} from Ollama /api/embeddings response
std::vector<float> OllamaClient::parseEmbedding(const std::string& body) {
    size_t p = body.find("\"embedding\"");
    if (p == std::string::npos) return {};
    p = body.find('[', p);
    if (p == std::string::npos) return {};
    // Find matching ]  — embeddings can be large (768+ floats)
    size_t e = p + 1, depth = 1;
    while (e < body.size() && depth > 0) {
        if (body[e] == '[') depth++;
        else if (body[e] == ']') depth--;
        e++;
    }
    return parseVec(body.substr(p + 1, e - p - 2));
}

// Parse {"response":"..."} from Ollama /api/generate response
std::string OllamaClient::parseResponse(const std::string& body) {
    return extractStr(body, "response");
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
    std::string body = "{\"model\":\"" + embedModel + "\",\"prompt\":\"" + esc(text) + "\"}";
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
            reason = "Ollama returned HTTP " + std::to_string(res->status)
                   + ": " + res->body.substr(0, 200);
            retryable = res->status >= 500;   // 4xx (e.g. model not pulled) won't fix itself
        } else {
            auto emb = parseEmbedding(res->body);
            if (!emb.empty()) return emb;
            reason = "Ollama response had no embedding";
            retryable = false;
        }

        std::cerr << "[Ollama] embed attempt " << attempt << "/" << maxAttempts
                  << " failed: " << reason << std::endl;

        if (!retryable || attempt == maxAttempts) break;
        std::this_thread::sleep_for(std::chrono::seconds(attempt));   // 1s, 2s
    }

    if (error) *error = reason;
    return {};
}

// Returns error string if Ollama is unavailable
std::string OllamaClient::generate(const std::string& prompt) {
    httplib::Client cli(host, port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(180, 0);   // LLMs can be slow
    std::string body = "{\"model\":\"" + genModel + "\","
                       "\"prompt\":\"" + esc(prompt) + "\","
                       "\"stream\":false}";
    auto res = cli.Post("/api/generate", body, "application/json");
    if (!res || res->status != 200)
        return "ERROR: Ollama unavailable. Run: ollama serve";
    return parseResponse(res->body);
}
