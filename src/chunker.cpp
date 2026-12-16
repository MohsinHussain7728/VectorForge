#include "chunker.h"

#include "logger.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

bool validateChunkConfig(const ChunkConfig& c, std::string* why)
{
    auto fail = [&](const std::string& msg) { if (why) *why = msg; return false; };
    if (c.words < kMinChunkWords || c.words > kMaxChunkWords)
        return fail("chunk size must be from " + std::to_string(kMinChunkWords) + " to " +
                    std::to_string(kMaxChunkWords) + " words");
    if (c.overlap < 0 || c.overlap > c.words / 2)
        return fail("chunk overlap must be from 0 to half the chunk size (" +
                    std::to_string(c.words / 2) + " words)");
    return true;
}

ChunkConfig chunkConfigFromEnv()
{
    ChunkConfig c;
    auto readInt = [](const char* name, int& out) {
        const char* v = std::getenv(name);
        if (!v || !*v) return;
        char* end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (*end || n < 0 || n > 1000000) {
            LOG_WARN("Chunker", name << "='" << v << "' is not a number; ignored");
            return;
        }
        out = static_cast<int>(n);
    };
    ChunkConfig fromEnv = c;
    readInt("VF_CHUNK_WORDS", fromEnv.words);
    readInt("VF_CHUNK_OVERLAP", fromEnv.overlap);

    std::string why;
    if (!validateChunkConfig(fromEnv, &why)) {
        LOG_WARN("Chunker", "VF_CHUNK_WORDS/VF_CHUNK_OVERLAP ignored: " << why
                 << "; using " << c.words << "/" << c.overlap);
        return c;
    }
    return fromEnv;
}

std::vector<std::string> chunkText(const std::string& text,
                                   int chunkWords, int overlapWords)
{
    std::istringstream ss(text);
    std::vector<std::string> words;
    std::string w;
    while (ss >> w) words.push_back(w);

    if (words.empty()) return {};
    chunkWords = std::max(chunkWords, 1);
    if ((int)words.size() <= chunkWords) return {text};

    // A step of 0 or less (overlap >= chunk size) would never advance.
    int step = std::max(chunkWords - std::max(overlapWords, 0), 1);

    std::vector<std::string> chunks;
    for (int i = 0; i < (int)words.size(); i += step) {
        int end = std::min(i + chunkWords, (int)words.size());
        std::string chunk;
        for (int j = i; j < end; j++) { if (j > i) chunk += ' '; chunk += words[j]; }
        chunks.push_back(chunk);
        if (end == (int)words.size()) break;
    }
    return chunks;
}
