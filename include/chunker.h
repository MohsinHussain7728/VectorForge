#pragma once

#include <string>
#include <vector>

// How chunk boundaries are chosen:
//   Words       windows of exactly `words` words (cuts mid-sentence)
//   Sentences   whole sentences, packed up to `words` words
//   Paragraphs  as Sentences, but a paragraph break also ends a chunk that
//               is at least half full
enum class ChunkStrategy { Words, Sentences, Paragraphs };

const char* chunkStrategyName(ChunkStrategy s);                      // "words", ...
bool parseChunkStrategy(const std::string& name, ChunkStrategy& out); // false if unknown

// How /doc/insert splits text: chunks of at most `words` words; consecutive
// chunks share about `overlap` words (Words: exactly; Sentences/Paragraphs:
// the whole trailing sentences that fit in it).
// Defaults chosen with the evaluation harness (Sprint 5 Task 5): sentence
// chunks of up to 100 words retrieved and answered better than 250-word
// windows (see README, "Chunking Strategies").
struct ChunkConfig {
    int words   = 100;
    int overlap = 15;
    ChunkStrategy strategy = ChunkStrategy::Sentences;
};

constexpr int kMinChunkWords = 10;
constexpr int kMaxChunkWords = 1000;   // nomic-embed-text truncates long inputs

// overlap may be at most half the chunk size, so a document never produces
// more than about twice as many chunks (and embedding calls) as without overlap.
bool validateChunkConfig(const ChunkConfig& c, std::string* why = nullptr);

// Defaults from VF_CHUNK_WORDS, VF_CHUNK_OVERLAP and VF_CHUNK_STRATEGY; unset
// or invalid values keep the built-in defaults (invalid ones are logged).
ChunkConfig chunkConfigFromEnv();

// Splits `text` into chunks of whitespace-separated words (the Words
// strategy). A text of at most chunkWords words is returned unchanged as one
// chunk.
std::vector<std::string> chunkText(
    const std::string& text,
    int chunkWords = 250,
    int overlapWords = 30);

// Splits `text` with any strategy. A text of at most cfg.words words is
// returned unchanged as one chunk. Sentences/Paragraphs chunks keep paragraph
// breaks as "\n\n" and single-space everything else; a sentence longer than
// cfg.words is cut into word windows.
std::vector<std::string> chunkText(const std::string& text, const ChunkConfig& cfg);

// The sentences of `text` in order, whitespace collapsed. A sentence ends at
// '.', '!' or '?' (optionally followed by closing quotes or brackets) when
// whitespace and then an upper-case letter, digit or opening quote follow, or
// at a paragraph break (a blank line). `paragraphStart[i]` is true when
// sentence i begins a paragraph.
std::vector<std::string> splitSentences(const std::string& text, std::vector<bool>* paragraphStart = nullptr);
