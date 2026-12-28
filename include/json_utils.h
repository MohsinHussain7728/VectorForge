#pragma once
// JSON helpers for the REST API, built on nlohmann/json.
//
// Response contract (all endpoints):
//   success  ->  HTTP 2xx, a JSON object (legacy list endpoints /items and
//                /doc/list still return a bare array)
//   error    ->  HTTP 4xx/5xx, {"error": "<human-readable message>",
//                               "code":  "<machine-readable code>"}

#include "httplib.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

// Insertion-ordered, so responses keep the field order they are built in.
using Json = nlohmann::ordered_json;

// Machine-readable error codes, one per kind of failure.
namespace err {
constexpr const char* InvalidJson      = "invalid_json";        // 400 body is not a JSON object
constexpr const char* InvalidArgument  = "invalid_argument";    // 400 field missing / wrong type / out of range
constexpr const char* NotFound         = "not_found";           // 404 id or route does not exist
constexpr const char* MethodNotAllowed = "method_not_allowed";  // 405
constexpr const char* DimMismatch      = "dimension_mismatch";  // 409 embedding size differs from stored data
constexpr const char* StorageError     = "storage_error";       // 500 SQLite failed
constexpr const char* Internal         = "internal_error";      // 500 unexpected exception
constexpr const char* OllamaError      = "ollama_unavailable";  // 503 embedding/generation backend failed
}

// Serialise as compact JSON; invalid UTF-8 (e.g. old stored data) becomes U+FFFD
// instead of throwing.
std::string dumpJson(const Json& j);

void sendJson(httplib::Response& res, const Json& body, int status = 200);

// Sends {"error": message, "code": code} with the given status.
void sendError(httplib::Response& res, int status, const char* code, const std::string& message);

// Parses the request body as a JSON object; on failure sends 400 invalid_json
// and returns false.
bool parseJsonBody(const httplib::Request& req, httplib::Response& res, Json& out);

// Typed field readers for request bodies.
enum class FieldStatus { Missing, Ok, Invalid };
FieldStatus getString(const Json& obj, const char* key, std::string& out);       // JSON string
FieldStatus getInt(const Json& obj, const char* key, int& out);                  // JSON integer in int range
FieldStatus getFloatArray(const Json& obj, const char* key, std::vector<float>& out);  // array of finite numbers
FieldStatus getIntArray(const Json& obj, const char* key, std::vector<int>& out);      // array of integers in int range
FieldStatus getNumber(const Json& obj, const char* key, double& out);                  // finite JSON number (int or float)

// Query-string parsers: strict, whole input must be valid.
bool parseIntStrict(const std::string& s, int& out);                      // base-10 int, no '+' or spaces
bool parseVecStrict(const std::string& s, std::vector<float>& out);       // comma-separated finite numbers

// Pagination from ?offset=&limit= (offset >= 0, limit 1..kMaxPageLimit).
// `requested` is false when neither parameter was given; then limit is
// `defaultLimit` (0 = no limit). On a bad value sends 400 and returns false.
constexpr int kMaxPageLimit = 1000;
struct Page {
    int offset = 0;
    int limit = 0;
    bool requested = false;
};
bool parsePage(const httplib::Request& req, httplib::Response& res, Page& page, int defaultLimit = 0);

// Rounds to `decimals` places so floats serialise compactly (0.1 not 0.10000000149).
double roundTo(float v, int decimals);
Json roundedArray(const std::vector<float>& v, int decimals);

// Cuts to at most maxBytes without splitting a UTF-8 character.
std::string utf8Truncate(const std::string& s, size_t maxBytes);

void cors(httplib::Response& res);
