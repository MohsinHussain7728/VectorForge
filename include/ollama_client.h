#pragma once

#include "httplib.h"

#include <optional>
#include <string>
#include <vector>

struct OllamaHealth
{
    bool reachable = false;
    long long latencyMs = 0;
    std::vector<std::string> models;   // installed models, as Ollama names them
    bool embedModelInstalled = false;
    bool genModelInstalled = false;
    std::string error;                 // why it is unreachable, if it is

    bool ok() const { return reachable && embedModelInstalled && genModelInstalled; }
};

class OllamaClient
{
private:

    std::string host;
    int port;

    // Returns empty on a malformed response.
    std::vector<float> parseEmbedding(const std::string& body);

    // "Ollama returned HTTP <status>: <Ollama's error message or body>"
    static std::string describeHttpError(const httplib::Response& res);

public:

    std::string embedModel = "nomic-embed-text";
    std::string genModel = "llama3.2";

    // Sent as Ollama "options" when set; unset uses the model's defaults.
    // The RAG evaluation sets temperature 0 and a seed for repeatable answers.
    std::optional<double> genTemperature;
    std::optional<int> genSeed;

    OllamaClient(const std::string& h = "127.0.0.1", int p = 11434);

    bool isAvailable();

    // Asks /api/tags (2 s timeout) and checks embedModel and genModel are
    // installed. "llama3.2" matches "llama3.2:latest" but not "llama3.2:1b".
    OllamaHealth health();

    // Returns an empty vector on failure; if `error` is given, it receives the reason.
    // Transient failures (no connection, timeout, HTTP 5xx) are retried with backoff,
    // which covers Ollama still loading the model after a cold start.
    std::vector<float> embed(const std::string& text, std::string* error = nullptr);

    // On failure: with `error`, returns "" and sets the reason; without it,
    // returns an "ERROR: ..." string (legacy behaviour).
    std::string generate(const std::string& prompt, std::string* error = nullptr);
};
