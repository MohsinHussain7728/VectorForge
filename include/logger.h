#pragma once
// Minimal thread-safe logger. One line per message, on stderr:
//
//   2026-12-17T10:15:03.123Z INFO  [Storage] Database opened: data/vectorforge.db
//
// Usage:  LOG_INFO("Storage", "opened " << path);
// Level:  logger::setLevel(...) or env VF_LOG_LEVEL=debug|info|warn|error|off

#include <sstream>
#include <string>

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3, Off = 4 };

namespace logger {

void setLevel(LogLevel level);
LogLevel level();

// Parses "debug" / "info" / "warn" / "error" / "off" (case-insensitive).
bool parseLevel(const std::string& name, LogLevel& out);

// Applies VF_LOG_LEVEL if set; returns false if it is set but not valid.
bool configureFromEnv();

void write(LogLevel level, const char* component, const std::string& message);

// Current UTC time as ISO-8601 with milliseconds, e.g. 2026-12-17T10:15:03.123Z
std::string utcNow();

// Redirects output (default std::cerr; nullptr restores it). Thread-safe,
// so tests can capture lines written by server threads.
void setSink(std::ostream* out);

} // namespace logger

#define VF_LOG(lvl, component, expr)                                   \
    do {                                                               \
        if ((lvl) >= logger::level()) {                                \
            std::ostringstream vf_log_ss;                              \
            vf_log_ss << expr;                                         \
            logger::write((lvl), (component), vf_log_ss.str());        \
        }                                                              \
    } while (0)

#define LOG_DEBUG(component, expr) VF_LOG(LogLevel::Debug, component, expr)
#define LOG_INFO(component, expr)  VF_LOG(LogLevel::Info,  component, expr)
#define LOG_WARN(component, expr)  VF_LOG(LogLevel::Warn,  component, expr)
#define LOG_ERROR(component, expr) VF_LOG(LogLevel::Error, component, expr)
