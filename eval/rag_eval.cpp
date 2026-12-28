// RAG evaluation harness: measures retrieval quality, answer quality and
// latency of the VectorForge document pipeline against a labelled dataset.
//
// It runs the same code the server runs for /doc/insert and /doc/ask
// (chunkText -> OllamaClient::embed -> DocumentDB::search -> buildRagPrompt
// -> OllamaClient::generate) on an in-memory DocumentDB, so it never touches
// data/vectorforge.db. Requires Ollama with the embedding and LLM models.
//
// Build and run: .\eval\run_eval.ps1 [options]   (see --help)

#include "chunker.h"
#include "distance_utils.h"
#include "document_db.h"
#include "json_utils.h"
#include "logger.h"
#include "ollama_client.h"
#include "rag.h"
#include "rag_metrics.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using rageval::Stats;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    std::string dataset = "eval/dataset.json";
    std::string out;
    int k = RetrievalConfig().k;                  // the server defaults
    float maxDist = RetrievalConfig().maxDistance;
    int maxContextWords = RetrievalConfig().maxContextWords;
    std::vector<int> sweepK;                      // sweep mode when either is set
    std::vector<float> sweepDist;
    ChunkConfig chunk;         // the server default (100 / 15, sentences)
    bool generate = true;
    bool scopeRelevant = false;   // --scope relevant: filter each question to its relevant documents
    std::string host = "127.0.0.1";
    int port = 11434;
    double temperature = 0.0;
    int seed = 42;
};

const char* kUsage =
    "Usage: rag_eval [options]\n"
    "  --dataset PATH      labelled dataset (default eval/dataset.json)\n"
    "  --out PATH          also write full results as JSON\n"
    "  --k N               chunks retrieved per question, 1-50 (default: server default)\n"
    "  --max-dist D        cosine distance cutoff, 0-2 (default: server default)\n"
    "  --max-context-words N  prompt context budget (default: server default)\n"
    "  --chunk-words N     chunk size in words (default: server default)\n"
    "  --overlap N         chunk overlap in words (default: server default)\n"
    "  --chunk-strategy S  words, sentences or paragraphs (default: server default)\n"
    "  --no-generate       retrieval metrics only; skip the LLM (much faster)\n"
    "  --scope none|relevant  relevant: limit each question to its relevant documents\n"
    "                      with a docIds filter, like a user choosing the document\n"
    "                      (unanswerable questions stay unfiltered; default none)\n"
    "  --ollama HOST:PORT  Ollama address (default 127.0.0.1:11434)\n"
    "  --seed N            generation seed (default 42; temperature is 0)\n"
    "  --sweep-k LIST      retrieval-only sweep over k values, e.g. 1,2,3,5\n"
    "  --sweep-max-dist LIST  ... and/or over cutoffs, e.g. 0.5,0.55,0.6,0.7\n"
    "                      (one table row per combination; embeds everything once)\n";

double ms(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

double r4(double v) {
    return std::round(v * 10000.0) / 10000.0;
}

Json statsJson(const Stats& s) {
    return {{"n", s.n}, {"mean", r4(s.mean)}, {"min", r4(s.min)},
            {"p50", r4(s.p50)}, {"p95", r4(s.p95)}, {"max", r4(s.max)}};
}

bool parseArgs(int argc, char** argv, Options& o, std::string& err) {
    auto need = [&](int& i) -> const char* {
        if (i + 1 >= argc) { err = std::string(argv[i]) + " needs a value"; return nullptr; }
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        const char* v = nullptr;
        if (a == "--help" || a == "-h") { std::cout << kUsage; std::exit(0); }
        else if (a == "--no-generate") o.generate = false;
        else if (a == "--dataset") { if (!(v = need(i))) return false; o.dataset = v; }
        else if (a == "--out") { if (!(v = need(i))) return false; o.out = v; }
        else if (a == "--k") {
            if (!(v = need(i))) return false;
            if (!parseIntStrict(v, o.k) || o.k < 1 || o.k > kMaxTopK) { err = "--k must be 1-50"; return false; }
        }
        else if (a == "--max-dist") {
            if (!(v = need(i))) return false;
            std::vector<float> f;
            if (!parseVecStrict(v, f) || f.size() != 1 || f[0] <= 0 || f[0] > 2) { err = "--max-dist must be in (0, 2]"; return false; }
            o.maxDist = f[0];
        }
        else if (a == "--chunk-words") {
            if (!(v = need(i))) return false;
            if (!parseIntStrict(v, o.chunk.words)) { err = "--chunk-words must be an integer"; return false; }
        }
        else if (a == "--chunk-strategy") {
            if (!(v = need(i))) return false;
            if (!parseChunkStrategy(v, o.chunk.strategy)) { err = "--chunk-strategy must be words, sentences or paragraphs"; return false; }
        }
        else if (a == "--overlap") {
            if (!(v = need(i))) return false;
            if (!parseIntStrict(v, o.chunk.overlap)) { err = "--overlap must be an integer"; return false; }
        }
        else if (a == "--scope") {
            if (!(v = need(i))) return false;
            std::string s = v;
            if (s != "none" && s != "relevant") { err = "--scope must be none or relevant"; return false; }
            o.scopeRelevant = s == "relevant";
        }
        else if (a == "--max-context-words") {
            if (!(v = need(i))) return false;
            if (!parseIntStrict(v, o.maxContextWords) || o.maxContextWords < kMinContextWords ||
                o.maxContextWords > kMaxContextWords) { err = "--max-context-words must be 100-20000"; return false; }
        }
        else if (a == "--sweep-k") {
            if (!(v = need(i))) return false;
            std::vector<float> f;
            if (!parseVecStrict(v, f)) { err = "--sweep-k must be a comma-separated list of integers"; return false; }
            for (float x : f) {
                if (x != std::floor(x) || x < 1 || x > kMaxTopK) { err = "--sweep-k values must be integers 1-50"; return false; }
                o.sweepK.push_back(static_cast<int>(x));
            }
        }
        else if (a == "--sweep-max-dist") {
            if (!(v = need(i))) return false;
            if (!parseVecStrict(v, o.sweepDist)) { err = "--sweep-max-dist must be a comma-separated list of numbers"; return false; }
            for (float x : o.sweepDist)
                if (x <= 0 || x > kMaxCosineDistance) { err = "--sweep-max-dist values must be in (0, 2]"; return false; }
        }
        else if (a == "--seed") {
            if (!(v = need(i))) return false;
            if (!parseIntStrict(v, o.seed)) { err = "--seed must be an integer"; return false; }
        }
        else if (a == "--ollama") {
            if (!(v = need(i))) return false;
            std::string hp = v;
            size_t c = hp.rfind(':');
            if (c == std::string::npos || !parseIntStrict(hp.substr(c + 1), o.port)) { err = "--ollama must be HOST:PORT"; return false; }
            o.host = hp.substr(0, c);
        }
        else { err = "unknown option " + a; return false; }
    }
    std::string why;
    if (!validateChunkConfig(o.chunk, &why)) { err = why; return false; }
    return true;
}

struct Doc {
    std::string title, sourceType, text;
};

struct Question {
    std::string id, text, kind;
    std::vector<std::string> relevant;   // document titles; empty = unanswerable
    std::string evidence;
    std::vector<std::string> expect;
    std::vector<std::string> reject;     // terms a correct answer must not contain
    bool notInDocs = false;              // relevant document, but it lacks the answer
    bool answerable() const { return !relevant.empty() && !notInDocs; }
    bool unanswerable() const { return relevant.empty(); }
};

bool loadDataset(const std::string& path, std::string& name, std::vector<Doc>& docs,
                 std::vector<Question>& qs, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    Json j = Json::parse(ss.str(), nullptr, false);
    if (!j.is_object() || !j["documents"].is_array() || !j["questions"].is_array()) {
        err = path + ": expected {\"documents\":[...],\"questions\":[...]}";
        return false;
    }
    getString(j, "name", name);
    std::set<std::string> titles;
    for (const auto& d : j["documents"]) {
        Doc doc;
        if (!d.is_object() || getString(d, "title", doc.title) != FieldStatus::Ok ||
            getString(d, "text", doc.text) != FieldStatus::Ok) {
            err = "every document needs a title and text";
            return false;
        }
        if (getString(d, "sourceType", doc.sourceType) != FieldStatus::Ok) doc.sourceType = "text";
        if (!titles.insert(doc.title).second) { err = "duplicate document title: " + doc.title; return false; }
        docs.push_back(doc);
    }
    for (const auto& q : j["questions"]) {
        Question x;
        if (!q.is_object() || getString(q, "id", x.id) != FieldStatus::Ok ||
            getString(q, "question", x.text) != FieldStatus::Ok) {
            err = "every question needs an id and question";
            return false;
        }
        getString(q, "kind", x.kind);
        if (q.contains("relevant"))
            for (const auto& r : q["relevant"]) x.relevant.push_back(r.get<std::string>());
        if (q.contains("expect"))
            for (const auto& e : q["expect"]) x.expect.push_back(e.get<std::string>());
        if (q.contains("reject"))
            for (const auto& e : q["reject"]) x.reject.push_back(e.get<std::string>());
        getString(q, "evidence", x.evidence);
        x.notInDocs = q.contains("notInDocs") && q["notInDocs"].is_boolean() && q["notInDocs"].get<bool>();
        for (const auto& r : x.relevant)
            if (!titles.count(r)) { err = x.id + ": unknown relevant document '" + r + "'"; return false; }
        if (x.answerable() && x.evidence.empty()) { err = x.id + ": answerable questions need evidence"; return false; }
        if (x.notInDocs && (x.relevant.empty() || !x.evidence.empty())) {
            err = x.id + ": notInDocs questions need relevant documents and no evidence";
            return false;
        }
        qs.push_back(x);
    }
    return true;
}

struct ChunkInfo {
    std::string docTitle, text;
};

struct Result {
    const Question* q = nullptr;
    std::vector<int> ids;
    std::vector<float> dists;
    bool docHit = false, evidenceHit = false;
    double rr = 0, precision = 0, fullRr = 0, annAgreement = 1;
    int fullRank = 0;                 // rank of the first evidence chunk in the exact ranking
    bool evidenceSplit = false;       // no single chunk holds the evidence
    double evidenceDist = -1, bestNonRelevantDist = -1, top1Dist = -1;
    std::string answer, error;
    bool answerOk = false;
    bool abstained = false;           // the answer says the information is not available
    std::vector<int> cited;           // valid source numbers cited in the answer
    int invalidCitations = 0;         // cited numbers with no such source
    bool citationCorrect = false;     // a cited source contains the evidence
    int duplicates = 0;               // retrieved chunks repeating an earlier one's text
    int contextWords = 0;             // words of retrieved chunk text (the prompt context)
    double embedMs = 0, searchMs = 0, generateMs = 0, totalMs = 0;
};

// Retrieval metrics for one question's retrieved chunks.
struct Scored {
    std::vector<int> ids;
    std::vector<float> dists;
    bool docHit = false, evidenceHit = false;
    double rr = 0, precision = 0;
};

Scored score(const Question& q, const std::vector<std::pair<float, DocItem>>& hits,
             const std::set<int>& evidence, std::map<int, ChunkInfo>& chunks) {
    Scored s;
    std::vector<bool> isEvidence, isRelevantDoc;
    for (const auto& [d, item] : hits) {
        s.ids.push_back(item.id);
        s.dists.push_back(d);
        isEvidence.push_back(evidence.count(item.id) > 0);
        isRelevantDoc.push_back(std::find(q.relevant.begin(), q.relevant.end(), chunks[item.id].docTitle) != q.relevant.end());
    }
    s.evidenceHit = std::find(isEvidence.begin(), isEvidence.end(), true) != isEvidence.end();
    s.docHit = std::find(isRelevantDoc.begin(), isRelevantDoc.end(), true) != isRelevantDoc.end();
    s.rr = rageval::reciprocalRank(isEvidence);
    s.precision = rageval::precision(isRelevantDoc);
    return s;
}

// The filter a question is searched with: none, or with --scope relevant its
// relevant documents (unanswerable questions have none and stay unfiltered).
SearchFilter scopeFor(const Options& opt, const Question& q, const std::map<std::string, int>& docIdByTitle) {
    SearchFilter f;
    if (opt.scopeRelevant)
        for (const auto& t : q.relevant) f.docIds.push_back(docIdByTitle.at(t));
    return f;
}

// Retrieval-only grid over k and max distance. Questions are embedded once.
int runSweep(const Options& opt, OllamaClient& ollama, DocumentDB& db, const std::vector<Question>& qs,
             std::map<std::string, std::set<int>>& evidenceChunks, std::map<int, ChunkInfo>& chunks,
             const std::map<std::string, int>& docIdByTitle, const std::string& datasetName, const Json& config) {
    std::vector<std::vector<float>> embs;
    for (const auto& q : qs) {
        std::string why;
        embs.push_back(ollama.embed(q.text, &why));
        if (embs.back().empty()) { std::cerr << "error: embedding question " << q.id << " failed: " << why << "\n"; return 3; }
    }
    std::vector<int> ks = opt.sweepK.empty() ? std::vector<int>{opt.k} : opt.sweepK;
    std::vector<float> ds = opt.sweepDist.empty() ? std::vector<float>{opt.maxDist} : opt.sweepDist;

    std::printf("%-4s %-8s %-10s %-7s %-10s %-10s %-12s %-12s %s\n", "k", "maxDist", "recall@k", "MRR",
                "ctx.prec", "private", "ans.empty", "unans.noise", "avg.chunks");
    Json rows = Json::array();
    for (int k : ks) {
        for (float d : ds) {
            int n = 0, ev = 0, docHit = 0, empty = 0, precN = 0, unans = 0, noisy = 0, totalChunks = 0, priv = 0, privHit = 0;
            double rr = 0, prec = 0;
            for (size_t i = 0; i < qs.size(); i++) {
                const auto& q = qs[i];
                RetrievalConfig cfg{k, d, opt.maxContextWords};
                auto hits = retrieveContext(db, embs[i], cfg, true, scopeFor(opt, q, docIdByTitle)).hits;
                totalChunks += (int)hits.size();
                if (q.unanswerable()) {
                    unans++;
                    noisy += !hits.empty();
                    continue;
                }
                if (q.notInDocs)
                    continue;
                Scored s = score(q, hits, evidenceChunks[q.id], chunks);
                n++;
                ev += s.evidenceHit;
                docHit += s.docHit;
                rr += s.rr;
                if (hits.empty()) empty++;
                else { prec += s.precision; precN++; }
                if (q.kind == "private") { priv++; privHit += s.evidenceHit; }
            }
            auto f = [](double a, double b) { return b > 0 ? a / b : 0.0; };
            std::printf("%-4d %-8.3f %-10.4f %-7.4f %-10.4f %-10.4f %-12d %-12.4f %.2f\n", k, d, f(ev, n), f(rr, n),
                        f(prec, precN), f(privHit, priv), empty, f(noisy, unans), f(totalChunks, qs.size()));
            rows.push_back({{"k", k}, {"maxDist", r4(d)}, {"evidenceRecallAtK", r4(f(ev, n))},
                            {"hitAtK", r4(f(docHit, n))}, {"mrrAtK", r4(f(rr, n))},
                            {"contextPrecision", r4(f(prec, precN))}, {"privateRecallAtK", r4(f(privHit, priv))},
                            {"answerableNothingRetrieved", empty}, {"unanswerableNoiseRate", r4(f(noisy, unans))},
                            {"avgChunksRetrieved", r4(f(totalChunks, qs.size()))}});
        }
    }
    if (!opt.out.empty()) {
        Json report = {{"dataset", datasetName}, {"timestamp", logger::utcNow()}, {"config", config}, {"sweep", rows}};
        std::ofstream out(opt.out, std::ios::binary);
        if (!out) { std::cerr << "error: cannot write " << opt.out << "\n"; return 2; }
        out << report.dump(2, ' ', false, nlohmann::detail::error_handler_t::replace) << "\n";
        std::cout << "\nSweep results written to " << opt.out << "\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    std::string err;
    if (!parseArgs(argc, argv, opt, err)) {
        std::cerr << "error: " << err << "\n\n" << kUsage;
        return 2;
    }
    logger::setLevel(LogLevel::Warn);

    std::string datasetName;
    std::vector<Doc> docs;
    std::vector<Question> qs;
    if (!loadDataset(opt.dataset, datasetName, docs, qs, err)) {
        std::cerr << "error: " << err << "\n";
        return 2;
    }

    OllamaClient ollama(opt.host, opt.port);
    ollama.genTemperature = opt.temperature;
    ollama.genSeed = opt.seed;
    OllamaHealth health = ollama.health();
    if (!health.reachable || !health.embedModelInstalled || (opt.generate && !health.genModelInstalled)) {
        std::cerr << "error: Ollama is not ready: "
                  << (!health.reachable ? health.error : "a required model is not installed (ollama pull "
                      + (health.embedModelInstalled ? ollama.genModel : ollama.embedModel) + ")") << "\n";
        return 3;
    }

    // ── ingest, exactly as /doc/insert does ─────────────────────────
    DocumentDB db;   // no storage: nothing is written to disk
    std::map<int, ChunkInfo> chunks;
    std::map<std::string, int> docIdByTitle;
    std::vector<double> ingestEmbedMs;
    for (const auto& d : docs) {
        auto parts = chunkText(d.text, opt.chunk);
        std::vector<DocumentDB::NewChunk> batch;
        for (size_t i = 0; i < parts.size(); i++) {
            auto t0 = Clock::now();
            std::string why;
            auto emb = ollama.embed(parts[i], &why);
            ingestEmbedMs.push_back(ms(Clock::now() - t0));
            if (emb.empty()) { std::cerr << "error: embedding '" << d.title << "' failed: " << why << "\n"; return 3; }
            std::string title = parts.size() > 1
                ? d.title + " [" + std::to_string(i + 1) + "/" + std::to_string(parts.size()) + "]"
                : d.title;
            batch.push_back({title, parts[i], std::move(emb)});
        }
        std::vector<int> ids;
        DocumentDB::DocMeta meta{d.title, d.sourceType, ""};
        if (!db.insertBatch(batch, ids, meta)) { std::cerr << "error: inserting '" << d.title << "' failed\n"; return 3; }
        for (size_t i = 0; i < ids.size(); i++) chunks[ids[i]] = {d.title, parts[i]};
        docIdByTitle[d.title] = ids[0];
    }
    const auto stored = db.all();
    const std::string index = stored.size() < 10 ? "bruteforce" : "hnsw";

    // Which chunks hold each question's evidence (the chunking decides this).
    // Evidence that no single chunk contains (split across a chunk boundary)
    // cannot be retrieved whole: it counts as a retrieval miss.
    std::map<std::string, std::set<int>> evidenceChunks;
    std::set<std::string> splitEvidence;
    for (const auto& q : qs) {
        if (!q.answerable()) continue;
        const std::string ev = rageval::collapseSpace(q.evidence);
        bool inDoc = false;
        for (const auto& d : docs)
            if (std::find(q.relevant.begin(), q.relevant.end(), d.title) != q.relevant.end() &&
                rageval::collapseSpace(d.text).find(ev) != std::string::npos)
                inDoc = true;
        if (!inDoc) {
            std::cerr << "error: " << q.id << ": evidence \"" << q.evidence << "\" is not in its relevant document\n";
            return 2;
        }
        for (const auto& [id, c] : chunks)
            if (std::find(q.relevant.begin(), q.relevant.end(), c.docTitle) != q.relevant.end() &&
                rageval::collapseSpace(c.text).find(ev) != std::string::npos)
                evidenceChunks[q.id].insert(id);
        if (evidenceChunks[q.id].empty())
            splitEvidence.insert(q.id);
    }

    if (!opt.sweepK.empty() || !opt.sweepDist.empty()) {
        std::cout << "VectorForge retrieval sweep: " << datasetName << "\n"
                  << docs.size() << " documents, " << stored.size() << " chunks (" << index << "), "
                  << qs.size() << " questions | chunking=" << opt.chunk.words << "/" << opt.chunk.overlap << " " << chunkStrategyName(opt.chunk.strategy)
                  << " | " << ollama.embedModel << "\n\n";
        Json config = {{"chunkWords", opt.chunk.words}, {"overlapWords", opt.chunk.overlap},
                       {"chunkStrategy", chunkStrategyName(opt.chunk.strategy)},
                       {"embedModel", ollama.embedModel}, {"documents", docs.size()},
                       {"chunks", stored.size()}, {"index", index},
                       {"scope", opt.scopeRelevant ? "relevant" : "none"},
                       {"evidenceSplit", splitEvidence.size()}};
        std::cout << "evidence split across chunks: " << splitEvidence.size() << " questions\n\n";
        return runSweep(opt, ollama, db, qs, evidenceChunks, chunks, docIdByTitle, datasetName, config);
    }

    // Warm up (model load) so it does not count towards the first question.
    ollama.embed("warm up");
    if (opt.generate) ollama.generate("Reply with OK.");

    std::cout << "VectorForge RAG evaluation: " << datasetName << "\n"
              << docs.size() << " documents, " << stored.size() << " chunks (" << index << "), "
              << qs.size() << " questions | k=" << opt.k << " max-dist=" << opt.maxDist
              << " max-context-words=" << opt.maxContextWords << (opt.scopeRelevant ? " scope=relevant" : "")
              << " chunking=" << opt.chunk.words << "/" << opt.chunk.overlap << " " << chunkStrategyName(opt.chunk.strategy)
              << " | " << ollama.embedModel << (opt.generate ? " + " + ollama.genModel : std::string(" (no generation)"))
              << "\n\n";
    std::printf("%-4s %-12s %-5s %-6s %-8s %-8s %s\n", "id", "kind", "hit", "rank", "ev.dist", "answer", "question");

    // ── questions ───────────────────────────────────────────────────
    std::vector<Result> results;
    for (const auto& q : qs) {
        Result r;
        r.q = &q;
        r.evidenceSplit = splitEvidence.count(q.id) > 0;
        auto t0 = Clock::now();
        std::string why;
        auto qEmb = ollama.embed(q.text, &why);
        r.embedMs = ms(Clock::now() - t0);
        if (qEmb.empty()) { std::cerr << "error: embedding question " << q.id << " failed: " << why << "\n"; return 3; }

        auto t1 = Clock::now();
        RetrievalConfig cfg{opt.k, opt.maxDist, opt.maxContextWords};
        const SearchFilter scope = scopeFor(opt, q, docIdByTitle);
        ContextSelection sel = retrieveContext(db, qEmb, cfg, true, scope);   // what /doc/ask retrieves
        const auto& hits = sel.hits;
        r.searchMs = ms(Clock::now() - t1);
        Scored sc = score(q, hits, evidenceChunks[q.id], chunks);
        r.ids = sc.ids;
        r.dists = sc.dists;
        for (size_t i = 0; i < hits.size(); i++) {
            r.contextWords += rageval::wordCount(hits[i].second.text);
            for (size_t j = 0; j < i; j++)
                if (rageval::sameText(hits[i].second.text, hits[j].second.text)) { r.duplicates++; break; }
        }
        if (q.notInDocs)
            r.docHit = sc.docHit;

        // Exact ranking over every chunk in scope, for diagnosis and ANN agreement.
        std::vector<std::pair<float, int>> exact;
        for (const auto& c : stored)
            if (scope.matches(c)) exact.push_back({cosine(qEmb, c.emb), c.id});
        std::sort(exact.begin(), exact.end());
        r.top1Dist = exact.empty() ? -1 : exact[0].first;
        std::vector<int> exactTopK;
        for (size_t i = 0; i < exact.size() && (int)exactTopK.size() < opt.k; i++)
            if (exact[i].first <= opt.maxDist) exactTopK.push_back(exact[i].second);
        // Raw index results (before duplicate removal), so this measures HNSW only.
        std::vector<int> rawIds;
        for (const auto& [d, item] : db.search(qEmb, opt.k, opt.maxDist, scope)) rawIds.push_back(item.id);
        r.annAgreement = rageval::overlapRecall(rawIds, exactTopK);

        if (q.answerable()) {
            const auto& ev = evidenceChunks[q.id];
            r.evidenceHit = sc.evidenceHit;
            r.docHit = sc.docHit;
            r.rr = sc.rr;
            r.precision = sc.precision;
            for (size_t i = 0; i < exact.size(); i++) {
                int id = exact[i].second;
                if (ev.count(id) && r.fullRank == 0) {
                    r.fullRank = (int)i + 1;
                    r.evidenceDist = exact[i].first;
                }
                bool relDoc = std::find(q.relevant.begin(), q.relevant.end(), chunks[id].docTitle) != q.relevant.end();
                if (!relDoc && r.bestNonRelevantDist < 0) r.bestNonRelevantDist = exact[i].first;
            }
            r.fullRr = r.fullRank ? 1.0 / r.fullRank : 0.0;
        }

        if (opt.generate) {
            std::string prompt = buildRagPrompt(q.text, hits);
            auto t2 = Clock::now();
            std::string gwhy;
            r.answer = ollama.generate(prompt, &gwhy);
            r.generateMs = ms(Clock::now() - t2);
            r.error = gwhy;
            r.answerOk = q.answerable() && gwhy.empty() && rageval::answerMatches(r.answer, q.expect, q.reject);
            r.abstained = gwhy.empty() && rageval::abstains(r.answer);
            const auto& ev = evidenceChunks[q.id];
            for (int n : parseCitations(r.answer)) {
                if (n < 1 || n > (int)hits.size()) { r.invalidCitations++; continue; }
                r.cited.push_back(n);
                if (ev.count(hits[n - 1].second.id)) r.citationCorrect = true;
            }
        }
        r.totalMs = ms(Clock::now() - t0);

        char dist[16] = "-";
        if (r.evidenceDist >= 0) std::snprintf(dist, sizeof dist, "%.3f", r.evidenceDist);
        std::string hit = q.answerable() ? (r.evidenceHit ? "yes" : r.docHit ? "doc" : "NO")
                        : q.notInDocs ? (r.docHit ? "doc" : "NO")
                                      : (r.ids.empty() ? "none" : std::to_string(r.ids.size()) + "!");
        std::string ans = !opt.generate ? "-" : !r.error.empty() ? "ERROR"
                        : q.notInDocs ? (r.abstained ? "says-no" : "INVENTS")
                        : !q.answerable() ? "n/a" : r.answerOk ? (r.citationCorrect ? "ok+cite" : "ok") : "MISS";
        std::printf("%-4s %-12s %-5s %-6s %-8s %-8s %s\n", q.id.c_str(), q.kind.c_str(), hit.c_str(),
                    q.answerable() ? std::to_string(r.fullRank).c_str() : "-", dist, ans.c_str(), q.text.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    // ── summary ─────────────────────────────────────────────────────
    struct Agg {
        int n = 0, docHits = 0, evHits = 0, empty = 0, answered = 0, answerOk = 0;
        double rr = 0, fullRr = 0, precisionSum = 0;
        int precisionN = 0;
        int wrongAbstentions = 0, citedAny = 0, citeCorrect = 0, citeEligible = 0, invalidCites = 0;
        int split = 0;   // evidence in no single chunk
    };
    std::map<std::string, Agg> byKind;
    Agg all;
    std::vector<double> evDist, nonRelDist, unansTop1, embedV, searchV, genV, totalV, annV;
    int unans = 0, unansNoisy = 0, unansRetrieved = 0, genErrors = 0;
    int nid = 0, nidDocHit = 0, nidAnswered = 0, nidAbstained = 0;
    int retrievedTotal = 0, duplicateTotal = 0;
    std::vector<double> ctxWords;
    for (const auto& r : results) {
        retrievedTotal += (int)r.ids.size();
        duplicateTotal += r.duplicates;
        if (!r.ids.empty()) ctxWords.push_back(r.contextWords);
        embedV.push_back(r.embedMs);
        searchV.push_back(r.searchMs);
        totalV.push_back(r.totalMs);
        annV.push_back(r.annAgreement);
        if (opt.generate) genV.push_back(r.generateMs);
        if (!r.error.empty()) genErrors++;
        if (r.q->notInDocs) {
            nid++;
            nidDocHit += r.docHit;
            if (opt.generate && r.error.empty()) { nidAnswered++; nidAbstained += r.abstained; }
            continue;
        }
        if (r.q->unanswerable()) {
            unans++;
            unansRetrieved += (int)r.ids.size();
            if (!r.ids.empty()) unansNoisy++;
            unansTop1.push_back(r.top1Dist);
            continue;
        }
        for (Agg* a : {&all, &byKind[r.q->kind]}) {
            a->n++;
            a->docHits += r.docHit;
            a->evHits += r.evidenceHit;
            a->rr += r.rr;
            a->fullRr += r.fullRr;
            a->split += r.evidenceSplit;
            if (r.ids.empty()) a->empty++;
            else { a->precisionSum += r.precision; a->precisionN++; }
            if (opt.generate && r.error.empty()) {
                a->answered++;
                a->answerOk += r.answerOk;
                a->wrongAbstentions += r.abstained;
                a->citedAny += !r.cited.empty();
                a->invalidCites += r.invalidCitations > 0;
                if (r.evidenceHit) { a->citeEligible++; a->citeCorrect += r.citationCorrect; }
            }
        }
        if (r.evidenceDist >= 0) evDist.push_back(r.evidenceDist);
        if (r.bestNonRelevantDist >= 0) nonRelDist.push_back(r.bestNonRelevantDist);
    }
    auto frac = [](double a, double b) { return b > 0 ? a / b : 0.0; };
    auto aggJson = [&](const Agg& a) {
        Json j = {{"questions", a.n},
                  {"hitAtK", r4(frac(a.docHits, a.n))},
                  {"evidenceRecallAtK", r4(frac(a.evHits, a.n))},
                  {"mrrAtK", r4(frac(a.rr, a.n))},
                  {"mrrFullRanking", r4(frac(a.fullRr, a.n))},
                  {"contextPrecision", r4(frac(a.precisionSum, a.precisionN))},
                  {"nothingRetrieved", a.empty},
                  {"evidenceSplit", a.split}};
        if (opt.generate) {
            j["answerAccuracy"] = r4(frac(a.answerOk, a.answered));
            j["wrongAbstentions"] = a.wrongAbstentions;
            j["citationRate"] = r4(frac(a.citedAny, a.answered));
            j["citationAccuracy"] = r4(frac(a.citeCorrect, a.citeEligible));
            j["answersWithInvalidCitation"] = a.invalidCites;
        }
        return j;
    };

    Json byKindJson = Json::object();
    for (const auto& [kind, a] : byKind) byKindJson[kind] = aggJson(a);

    Json qJson = Json::array();
    for (const auto& r : results) {
        Json dists = Json::array();
        for (float d : r.dists) dists.push_back(r4(d));
        Json e = {{"id", r.q->id}, {"kind", r.q->kind}, {"question", r.q->text},
                  {"retrievedIds", r.ids}, {"retrievedDistances", dists},
                  {"top1Distance", r4(r.top1Dist)}, {"annAgreement", r4(r.annAgreement)}};
        e["contextWords"] = r.contextWords;
        if (r.duplicates) e["duplicateChunks"] = r.duplicates;
        if (r.q->notInDocs) e["docHit"] = r.docHit;
        if (r.q->answerable()) {
            e["evidenceHit"] = r.evidenceHit;
            e["docHit"] = r.docHit;
            e["reciprocalRank"] = r4(r.rr);
            e["evidenceRankFull"] = r.fullRank;
            e["evidenceSplit"] = r.evidenceSplit;
            e["evidenceDistance"] = r4(r.evidenceDist);
            e["bestNonRelevantDistance"] = r4(r.bestNonRelevantDist);
        }
        if (opt.generate) {
            e["answer"] = r.answer;
            if (r.q->answerable()) e["answerOk"] = r.answerOk;
            e["abstained"] = r.abstained;
            e["citedSources"] = r.cited;
            if (r.invalidCitations) e["invalidCitations"] = r.invalidCitations;
            if (r.q->answerable()) e["citationCorrect"] = r.citationCorrect;
            if (!r.error.empty()) e["error"] = r.error;
        }
        e["latencyMs"] = {{"embed", r4(r.embedMs)}, {"search", r4(r.searchMs)},
                          {"generate", r4(r.generateMs)}, {"total", r4(r.totalMs)}};
        qJson.push_back(e);
    }

    Json report = {
        {"dataset", datasetName},
        {"timestamp", logger::utcNow()},
        {"config", {{"k", opt.k}, {"maxDist", r4(opt.maxDist)}, {"maxContextWords", opt.maxContextWords},
                    {"chunkWords", opt.chunk.words},
                    {"overlapWords", opt.chunk.overlap}, {"chunkStrategy", chunkStrategyName(opt.chunk.strategy)},
                    {"embedModel", ollama.embedModel},
                    {"genModel", opt.generate ? Json(ollama.genModel) : Json(nullptr)},
                    {"temperature", opt.temperature}, {"seed", opt.seed},
                    {"documents", docs.size()}, {"chunks", stored.size()}, {"index", index},
                    {"scope", opt.scopeRelevant ? "relevant" : "none"}}},
        {"retrieval", aggJson(all)},
        {"byKind", byKindJson},
        {"unanswerable", {{"questions", unans}, {"noiseRate", r4(frac(unansNoisy, unans))},
                          {"avgChunksRetrieved", r4(frac(unansRetrieved, unans))}}},
        {"notInDocs", {{"questions", nid}, {"relevantDocRetrieved", r4(frac(nidDocHit, nid))},
                       {"abstentionRate", opt.generate ? Json(r4(frac(nidAbstained, nidAnswered))) : Json(nullptr)}}},
        {"context", {{"duplicateChunkRate", r4(frac(duplicateTotal, retrievedTotal))},
                     {"duplicateChunks", duplicateTotal},
                     {"words", statsJson(rageval::summarize(ctxWords))}}},
        {"annAgreement", r4(rageval::summarize(annV).mean)},
        {"distances", {{"evidenceChunk", statsJson(rageval::summarize(evDist))},
                       {"bestNonRelevantChunk", statsJson(rageval::summarize(nonRelDist))},
                       {"unanswerableTop1", statsJson(rageval::summarize(unansTop1))}}},
        {"latencyMs", {{"ingestEmbedPerChunk", statsJson(rageval::summarize(ingestEmbedMs))},
                       {"embedQuestion", statsJson(rageval::summarize(embedV))},
                       {"search", statsJson(rageval::summarize(searchV))},
                       {"generate", statsJson(rageval::summarize(genV))},
                       {"endToEnd", statsJson(rageval::summarize(totalV))}}},
        {"generationErrors", genErrors},
        {"questions", qJson}};

    auto pct = [](double v) { char b[16]; std::snprintf(b, sizeof b, "%5.1f%%", v * 100); return std::string(b); };
    auto line = [](const char* label, const Stats& s, const char* unit) {
        std::printf("  %-26s p50 %8.2f  p95 %8.2f  mean %8.2f %s\n", label, s.p50, s.p95, s.mean, unit);
    };
    Json R = report["retrieval"];
    std::cout << "\nRetrieval (" << all.n << " answerable questions, k=" << opt.k << ")\n"
              << "  evidence recall@k         " << pct(R["evidenceRecallAtK"].get<double>()) << "   (chunk with the answer retrieved)\n"
              << "  hit@k (document)          " << pct(R["hitAtK"].get<double>()) << "\n"
              << "  MRR@k                     " << r4(R["mrrAtK"].get<double>()) << "\n"
              << "  MRR (full ranking)        " << r4(R["mrrFullRanking"].get<double>()) << "\n"
              << "  context precision         " << pct(R["contextPrecision"].get<double>()) << "   (retrieved chunks from the right document)\n"
              << "  nothing retrieved         " << all.empty << "\n"
              << "  evidence split by chunking " << all.split << "   (answer phrase in no single chunk: a miss)\n"
              << "  HNSW agreement with exact " << pct(report["annAgreement"].get<double>()) << "\n";
    for (const auto& [kind, a] : byKind)
        std::cout << "  [" << kind << "] recall@k " << pct(frac(a.evHits, a.n)) << ", MRR " << r4(frac(a.rr, a.n)) << " (" << a.n << ")\n";
    std::cout << "Unanswerable (" << unans << " questions)\n"
              << "  retrieved something       " << pct(frac(unansNoisy, unans)) << "   (ideal: 0%)\n";
    std::cout << "Not in the documents (" << nid << " questions: relevant document, answer absent)\n"
              << "  relevant doc retrieved    " << pct(frac(nidDocHit, nid)) << "\n";
    if (opt.generate)
        std::cout << "  says the docs lack it     " << pct(frac(nidAbstained, nidAnswered)) << "   (ideal: 100%; otherwise it invents an answer)\n";
    auto sCtx = rageval::summarize(ctxWords);
    std::printf("Context\n  duplicate chunks           %5.1f%%   (%d of %d retrieved chunks repeat another's text)\n"
                "  words per prompt          p50 %.0f  p95 %.0f  max %.0f\n",
                frac(duplicateTotal, retrievedTotal) * 100, duplicateTotal, retrievedTotal, sCtx.p50, sCtx.p95, sCtx.max);
    auto sEv = rageval::summarize(evDist), sNon = rageval::summarize(nonRelDist), sUn = rageval::summarize(unansTop1);
    std::printf("Cosine distances\n"
                "  evidence chunk            min %.3f  p50 %.3f  max %.3f\n"
                "  best wrong-document chunk min %.3f  p50 %.3f  max %.3f\n"
                "  top-1 for unanswerable    min %.3f  p50 %.3f  max %.3f\n",
                sEv.min, sEv.p50, sEv.max, sNon.min, sNon.p50, sNon.max, sUn.min, sUn.p50, sUn.max);
    if (opt.generate) {
        std::cout << "Answers (answerable questions)\n  keyword accuracy          " << pct(frac(all.answerOk, all.answered))
                  << "   (" << all.answerOk << "/" << all.answered << "; errors: " << genErrors << ")\n";
        for (const auto& [kind, a] : byKind)
            std::cout << "  [" << kind << "] " << a.answerOk << "/" << a.answered << "\n";
        std::cout << "  wrongly says docs lack it " << all.wrongAbstentions << "\n"
                  << "  cites a source            " << pct(frac(all.citedAny, all.answered)) << "\n"
                  << "  cites the right source    " << pct(frac(all.citeCorrect, all.citeEligible))
                  << "   (of answers whose evidence was retrieved)\n"
                  << "  cites a missing source    " << all.invalidCites << "\n";
    }
    std::cout << "Latency\n";
    line("embed question", rageval::summarize(embedV), "ms");
    line("search", rageval::summarize(searchV), "ms");
    if (opt.generate) line("generate", rageval::summarize(genV), "ms");
    line("end to end", rageval::summarize(totalV), "ms");

    if (!opt.out.empty()) {
        std::ofstream f(opt.out, std::ios::binary);
        if (!f) { std::cerr << "error: cannot write " << opt.out << "\n"; return 2; }
        f << report.dump(2, ' ', false, nlohmann::detail::error_handler_t::replace) << "\n";
        std::cout << "\nFull results written to " << opt.out << "\n";
    }
    return 0;
}
