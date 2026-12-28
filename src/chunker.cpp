#include "chunker.h"

#include "logger.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

const char* chunkStrategyName(ChunkStrategy s)
{
    switch (s) {
    case ChunkStrategy::Sentences:  return "sentences";
    case ChunkStrategy::Paragraphs: return "paragraphs";
    default:                        return "words";
    }
}

bool parseChunkStrategy(const std::string& name, ChunkStrategy& out)
{
    for (ChunkStrategy s : {ChunkStrategy::Words, ChunkStrategy::Sentences, ChunkStrategy::Paragraphs})
        if (name == chunkStrategyName(s)) { out = s; return true; }
    return false;
}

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
    if (const char* v = std::getenv("VF_CHUNK_STRATEGY"); v && *v && !parseChunkStrategy(v, fromEnv.strategy))
        LOG_WARN("Chunker", "VF_CHUNK_STRATEGY='" << v << "' ignored: use words, sentences or paragraphs");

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

static int countWords(const std::string& s)
{
    std::istringstream ss(s);
    std::string w;
    int n = 0;
    while (ss >> w) n++;
    return n;
}

std::vector<std::string> splitSentences(const std::string& text, std::vector<bool>* paragraphStart)
{
    std::vector<std::string> out;
    std::vector<bool> starts;
    std::string cur;
    bool newParagraph = true;
    auto flush = [&]() {
        if (!cur.empty()) {
            out.push_back(cur);
            starts.push_back(newParagraph);
            newParagraph = false;
        }
        cur.clear();
    };
    auto isCloser = [](char c) { return c == '"' || c == '\'' || c == ')' || c == ']'; };
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        unsigned char c = text[i];
        if (std::isspace(c)) {
            // Collapse the whitespace run; a run with two or more line breaks is a paragraph break.
            int breaks = 0;
            size_t j = i;
            while (j < n && std::isspace((unsigned char)text[j])) breaks += text[j++] == '\n';
            if (breaks >= 2) {
                flush();
                newParagraph = true;
            } else if (!cur.empty()) {
                cur += ' ';
            }
            i = j;
            continue;
        }
        cur += static_cast<char>(c);
        i++;
        if (c == '.' || c == '!' || c == '?') {
            while (i < n && isCloser(text[i])) cur += text[i++];
            size_t j = i;
            while (j < n && std::isspace((unsigned char)text[j]) && text[j] != '\n') j++;
            bool lineEnd = j < n && text[j] == '\n';
            while (j < n && std::isspace((unsigned char)text[j])) j++;
            unsigned char next = j < n ? text[j] : 0;
            bool sentenceStart = std::isupper(next) || std::isdigit(next) || next == '"' || next == '\'' || next == '(';
            if (j > i && (sentenceStart || lineEnd || j == n))
                flush();
        }
    }
    flush();
    if (paragraphStart) *paragraphStart = starts;
    return out;
}

std::vector<std::string> chunkText(const std::string& text, const ChunkConfig& cfg)
{
    if (cfg.strategy == ChunkStrategy::Words)
        return chunkText(text, cfg.words, cfg.overlap);
    const int maxWords = std::max(cfg.words, 1);
    if (countWords(text) == 0) return {};
    if (countWords(text) <= maxWords) return {text};

    std::vector<bool> paraStart;
    std::vector<std::string> sentences = splitSentences(text, &paraStart);
    std::vector<int> sw;
    for (const auto& s : sentences) sw.push_back(countWords(s));

    std::vector<std::string> chunks;
    std::vector<size_t> cur;   // sentence indices in the current chunk
    int curWords = 0;
    auto render = [&]() {
        std::string out;
        for (size_t k = 0; k < cur.size(); k++) {
            if (k) out += paraStart[cur[k]] ? "\n\n" : " ";
            out += sentences[cur[k]];
        }
        return out;
    };
    // Ends the current chunk; the next one starts with the trailing whole
    // sentences that fit in the overlap (never the whole chunk).
    auto flush = [&](bool keepOverlap) {
        if (cur.empty()) return;
        chunks.push_back(render());
        std::vector<size_t> carry;
        int carryWords = 0;
        if (keepOverlap)
            for (size_t k = cur.size(); k-- > 1;) {
                if (carryWords + sw[cur[k]] > cfg.overlap) break;
                carryWords += sw[cur[k]];
                carry.insert(carry.begin(), cur[k]);
            }
        cur = carry;
        curWords = carryWords;
    };
    for (size_t i = 0; i < sentences.size(); i++) {
        if (sw[i] > maxWords) {   // longer than a chunk: cut into word windows
            flush(false);
            for (auto& part : chunkText(sentences[i], maxWords, cfg.overlap)) chunks.push_back(part);
            continue;
        }
        bool paragraphBreak = cfg.strategy == ChunkStrategy::Paragraphs && paraStart[i] && curWords * 2 >= maxWords;
        if (!cur.empty() && (curWords + sw[i] > maxWords || paragraphBreak)) {
            flush(true);
            if (curWords + sw[i] > maxWords) {   // the overlap leaves no room: start fresh
                cur.clear();
                curWords = 0;
            }
        }
        cur.push_back(i);
        curWords += sw[i];
    }
    flush(false);
    return chunks;
}
