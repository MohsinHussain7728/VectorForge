#pragma once

#include "httplib.h"

#include <string>
#include <vector>

class OllamaClient
{
private:

    std::string host;
    int port;

    std::string esc(const std::string& s);

    std::vector<float> parseEmbedding(const std::string& body);

    std::string parseResponse(const std::string& body);

public:

    std::string embedModel = "nomic-embed-text";
    std::string genModel = "llama3.2";

    OllamaClient(const std::string& h = "127.0.0.1", int p = 11434);

    bool isAvailable();

    // Returns an empty vector on failure; if `error` is given, it receives the reason.
    // Transient failures (no connection, timeout, HTTP 5xx) are retried with backoff,
    // which covers Ollama still loading the model after a cold start.
    std::vector<float> embed(const std::string& text, std::string* error = nullptr);

    std::string generate(const std::string& prompt);
};