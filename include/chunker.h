#pragma once

#include <string>
#include <vector>

// How /doc/insert splits text: windows of `words` words, each starting
// `words - overlap` words after the previous one.
struct ChunkConfig {
    int words   = 250;
    int overlap = 30;
};

constexpr int kMinChunkWords = 10;
constexpr int kMaxChunkWords = 1000;   // nomic-embed-text truncates long inputs

// overlap may be at most half the chunk size, so a document never produces
// more than about twice as many chunks (and embedding calls) as without overlap.
bool validateChunkConfig(const ChunkConfig& c, std::string* why = nullptr);

// Defaults from VF_CHUNK_WORDS and VF_CHUNK_OVERLAP; unset or invalid values
// keep the built-in defaults (invalid ones are logged).
ChunkConfig chunkConfigFromEnv();

// Splits `text` into chunks of whitespace-separated words. A text of at most
// chunkWords words is returned unchanged as one chunk.
std::vector<std::string> chunkText(
    const std::string& text,
    int chunkWords = 250,
    int overlapWords = 30);
