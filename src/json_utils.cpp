#include "json_utils.h"

#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdlib>

std::string dumpJson(const Json& j) {
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

void sendJson(httplib::Response& res, const Json& body, int status) {
    res.status = status;
    res.set_content(dumpJson(body), "application/json");
}

void sendError(httplib::Response& res, int status, const char* code, const std::string& message) {
    sendJson(res, Json{{"error", message}, {"code", code}}, status);
}

bool parseJsonBody(const httplib::Request& req, httplib::Response& res, Json& out) {
    try {
        out = Json::parse(req.body);
    } catch (const Json::exception& e) {
        // parse_error for bad syntax, out_of_range for e.g. 1e999.
        // e.what() looks like "[json.exception.parse_error.101] parse error at ..."
        std::string what = e.what();
        auto p = what.find("] ");
        sendError(res, 400, err::InvalidJson,
                  "request body is not valid JSON: " + (p == std::string::npos ? what : what.substr(p + 2)));
        return false;
    }
    if (!out.is_object()) {
        sendError(res, 400, err::InvalidJson, "request body must be a JSON object");
        return false;
    }
    return true;
}

FieldStatus getString(const Json& obj, const char* key, std::string& out) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return FieldStatus::Missing;
    if (!it->is_string()) return FieldStatus::Invalid;
    out = it->get<std::string>();
    return FieldStatus::Ok;
}

// A JSON integer that fits in int; rejects 2.5, "3", true.
static bool toInt(const Json& j, int& out) {
    if (!j.is_number_integer()) return false;
    if (j.is_number_unsigned()) {
        auto v = j.get<std::uint64_t>();
        if (v > static_cast<std::uint64_t>(INT_MAX)) return false;
        out = static_cast<int>(v);
    } else {
        auto v = j.get<std::int64_t>();
        if (v < INT_MIN || v > INT_MAX) return false;
        out = static_cast<int>(v);
    }
    return true;
}

FieldStatus getInt(const Json& obj, const char* key, int& out) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return FieldStatus::Missing;
    int v;
    if (!toInt(*it, v)) return FieldStatus::Invalid;
    out = v;
    return FieldStatus::Ok;
}

FieldStatus getNumber(const Json& obj, const char* key, double& out) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return FieldStatus::Missing;
    if (!it->is_number()) return FieldStatus::Invalid;   // rejects "0.5", true
    double v = it->get<double>();
    if (!std::isfinite(v)) return FieldStatus::Invalid;
    out = v;
    return FieldStatus::Ok;
}

FieldStatus getIntArray(const Json& obj, const char* key, std::vector<int>& out) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return FieldStatus::Missing;
    if (!it->is_array()) return FieldStatus::Invalid;
    std::vector<int> v;
    v.reserve(it->size());
    for (const auto& e : *it) {
        int n;
        if (!toInt(e, n)) return FieldStatus::Invalid;
        v.push_back(n);
    }
    out = std::move(v);
    return FieldStatus::Ok;
}

bool parsePage(const httplib::Request& req, httplib::Response& res, Page& page, int defaultLimit) {
    page = Page{0, defaultLimit, false};
    if (req.has_param("offset")) {
        page.requested = true;
        if (!parseIntStrict(req.get_param_value("offset"), page.offset) || page.offset < 0) {
            sendError(res, 400, err::InvalidArgument, "'offset' must be an integer >= 0");
            return false;
        }
    }
    if (req.has_param("limit")) {
        page.requested = true;
        if (!parseIntStrict(req.get_param_value("limit"), page.limit) ||
            page.limit < 1 || page.limit > kMaxPageLimit) {
            sendError(res, 400, err::InvalidArgument,
                      "'limit' must be an integer from 1 to " + std::to_string(kMaxPageLimit));
            return false;
        }
    }
    return true;
}

FieldStatus getFloatArray(const Json& obj, const char* key, std::vector<float>& out) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return FieldStatus::Missing;
    if (!it->is_array()) return FieldStatus::Invalid;
    out.clear();
    out.reserve(it->size());
    for (const auto& x : *it) {
        if (!x.is_number()) return FieldStatus::Invalid;
        double d = x.get<double>();
        float f = static_cast<float>(d);
        if (!std::isfinite(d) || !std::isfinite(f)) return FieldStatus::Invalid;   // 1e999 / float overflow
        out.push_back(f);
    }
    return FieldStatus::Ok;
}

bool parseIntStrict(const std::string& s, int& out) {
    if (s.empty()) return false;
    int v = 0;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parseVecStrict(const std::string& s, std::vector<float>& out) {
    auto isSpace = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    out.clear();
    size_t start = 0;
    while (true) {
        size_t end = s.find(',', start);
        std::string tok = s.substr(start, end == std::string::npos ? std::string::npos : end - start);

        size_t a = 0, b = tok.size();
        while (a < b && isSpace(tok[a])) a++;
        while (b > a && isSpace(tok[b - 1])) b--;
        tok = tok.substr(a, b - a);
        if (tok.empty()) return false;

        errno = 0;
        char* stop = nullptr;
        float f = std::strtof(tok.c_str(), &stop);
        if (stop != tok.c_str() + tok.size() || errno == ERANGE || !std::isfinite(f))
            return false;
        out.push_back(f);

        if (end == std::string::npos) break;
        start = end + 1;
    }
    return true;
}

double roundTo(float v, int decimals) {
    double scale = std::pow(10.0, decimals);
    double r = std::round(static_cast<double>(v) * scale) / scale;
    return r == 0.0 ? 0.0 : r;   // turn -0.0 (tiny negative float error) into 0
}

Json roundedArray(const std::vector<float>& v, int decimals) {
    Json a = Json::array();
    for (float x : v) a.push_back(roundTo(x, decimals));
    return a;
}

std::string utf8Truncate(const std::string& s, size_t maxBytes) {
    if (s.size() <= maxBytes) return s;
    size_t n = maxBytes;
    // Step back over continuation bytes (10xxxxxx) to a character boundary.
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) n--;
    return s.substr(0, n);
}

void cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin",  "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
    res.set_header("Access-Control-Expose-Headers", "X-Total-Count");   // paginated lists
}
