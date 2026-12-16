#include "logger.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <mutex>

namespace {

std::atomic<int> gLevel{static_cast<int>(LogLevel::Info)};
std::mutex gWriteMutex;           // guards gSink and keeps lines whole
std::ostream* gSink = nullptr;    // nullptr = std::cerr

const char* levelName(LogLevel l) {
    switch (l) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Error: return "ERROR";
        default:              return "?    ";
    }
}

// UTC timestamp with milliseconds, e.g. 2026-12-17T10:15:03.123Z
std::string timestamp() {
    using namespace std::chrono;
    auto now = system_clock::now();
    std::time_t t = system_clock::to_time_t(now);
    int ms = static_cast<int>(duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, ms);
    return buf;
}

} // namespace

namespace logger {

std::string utcNow() { return timestamp(); }

void setLevel(LogLevel level) { gLevel = static_cast<int>(level); }

LogLevel level() { return static_cast<LogLevel>(gLevel.load()); }

bool parseLevel(const std::string& name, LogLevel& out) {
    std::string n = name;
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return std::tolower(c); });
    if (n == "debug") out = LogLevel::Debug;
    else if (n == "info") out = LogLevel::Info;
    else if (n == "warn" || n == "warning") out = LogLevel::Warn;
    else if (n == "error") out = LogLevel::Error;
    else if (n == "off" || n == "none") out = LogLevel::Off;
    else return false;
    return true;
}

bool configureFromEnv() {
    const char* env = std::getenv("VF_LOG_LEVEL");
    if (!env || !*env) return true;
    LogLevel l;
    if (!parseLevel(env, l)) return false;
    setLevel(l);
    return true;
}

void write(LogLevel level, const char* component, const std::string& message) {
    std::string line = timestamp() + " " + levelName(level) + " [" + component + "] " + message + "\n";
    std::lock_guard<std::mutex> lk(gWriteMutex);   // keep lines from different threads whole
    std::ostream& out = gSink ? *gSink : std::cerr;
    out << line << std::flush;
}

void setSink(std::ostream* out) {
    std::lock_guard<std::mutex> lk(gWriteMutex);
    gSink = out;
}

} // namespace logger
