#include "document_routes.h"

#include "chunker.h"
#include "json_utils.h"
#include "rag.h"

#include <algorithm>

static const int kMaxBulkDelete = 1000;
static const size_t kMaxSourceTypeLen = 32;
static const size_t kMaxFileNameLen = 255;
static const size_t kMaxFilterValues = 1000;

// Metadata of a chunk as returned by the list/search endpoints.
static Json chunkMeta(const DocItem &d)
{
    return {{"docId", d.docId},
            {"docTitle", d.docTitle},
            {"chunk", d.chunkIndex},
            {"chunks", d.chunkCount},
            {"sourceType", d.sourceType},
            {"originalFile", d.originalFile},
            {"createdAt", d.createdAt.empty() ? Json(nullptr) : Json(d.createdAt)}};
}

// If stored documents use a different embedding size than `embDims` (the
// embedding model was changed), answer 409 and return true.
static bool rejectDimMismatch(DocumentDB &docDB, size_t embDims, httplib::Response &res)
{
    int stored = docDB.getDims();
    if (docDB.size() == 0 || stored == (int)embDims)
        return false;
    sendError(res, 409, err::DimMismatch,
              "Embedding model returned " + std::to_string(embDims) +
              " dims but stored documents use " + std::to_string(stored) +
              ". Switch back to the original embedding model, or delete the existing documents first.");
    return true;
}

// Reads the optional "filter": {"docIds":[...], "sourceTypes":[...]}.
// On error sends 400 (malformed) or 404 (a docId that does not exist) and
// returns false.
static bool parseFilter(const Json &body, DocumentDB &docDB, SearchFilter &filter, httplib::Response &res)
{
    filter = SearchFilter();
    auto it = body.find("filter");
    if (it == body.end() || it->is_null())
        return true;
    const std::string shape = "\"filter\" must be an object with \"docIds\" (array of document ids) and/or "
                              "\"sourceTypes\" (array of strings), each non-empty with at most " +
                              std::to_string(kMaxFilterValues) + " values";
    if (!it->is_object()) {
        sendError(res, 400, err::InvalidArgument, shape);
        return false;
    }
    for (const auto &[key, value] : it->items())
        if (key != "docIds" && key != "sourceTypes") {
            sendError(res, 400, err::InvalidArgument, "unknown filter field \"" + key + "\"; " + shape);
            return false;
        }
    const Json &f = *it;
    auto ids = getIntArray(f, "docIds", filter.docIds);
    bool ok = ids != FieldStatus::Invalid &&
              (ids == FieldStatus::Missing || (!filter.docIds.empty() && filter.docIds.size() <= kMaxFilterValues));
    for (int id : filter.docIds)
        ok = ok && id >= 1;
    auto st = f.find("sourceTypes");
    if (ok && st != f.end() && !st->is_null()) {
        ok = st->is_array() && !st->empty() && st->size() <= kMaxFilterValues;
        for (size_t i = 0; ok && i < st->size(); i++) {
            const Json &v = (*st)[i];
            ok = v.is_string() && !v.get<std::string>().empty() && v.get<std::string>().size() <= kMaxSourceTypeLen;
            if (ok)
                filter.sourceTypes.push_back(v.get<std::string>());
        }
    }
    if (!ok) {
        sendError(res, 400, err::InvalidArgument, shape);
        return false;
    }
    std::sort(filter.docIds.begin(), filter.docIds.end());
    filter.docIds.erase(std::unique(filter.docIds.begin(), filter.docIds.end()), filter.docIds.end());
    for (int id : filter.docIds)
        if (!docDB.hasDocument(id)) {
            sendError(res, 404, err::NotFound, "filter: no document with docId " + std::to_string(id));
            return false;
        }
    return true;
}

// The filter as reported in responses; null when there is none.
static Json filterJson(const SearchFilter &f)
{
    if (f.empty())
        return nullptr;
    Json j = Json::object();
    if (!f.docIds.empty())
        j["docIds"] = f.docIds;
    if (!f.sourceTypes.empty())
        j["sourceTypes"] = f.sourceTypes;
    return j;
}

// Validates {"question":"...", optional "k":n, "maxDistance":d,
// "maxContextWords":w, "filter":{...}} for /doc/search and /doc/ask; unset
// values come from `defaults`.
// On error sends 400 (or 404, see parseFilter) and returns false.
static bool parseQuestion(const httplib::Request &req, const RetrievalConfig &defaults, DocumentDB &docDB,
                          std::string &question, RetrievalConfig &cfg, SearchFilter &filter,
                          httplib::Response &res)
{
    Json body;
    if (!parseJsonBody(req, res, body))
        return false;
    if (getString(body, "question", question) != FieldStatus::Ok ||
        question.find_first_not_of(" \t\r\n") == std::string::npos) {
        sendError(res, 400, err::InvalidArgument, "need \"question\" (non-empty string)");
        return false;
    }
    // A value of the wrong type is turned into an out-of-range one, so the
    // check below reports every problem with the same message.
    cfg = defaults;
    if (getInt(body, "k", cfg.k) == FieldStatus::Invalid)
        cfg.k = 0;
    if (getInt(body, "maxContextWords", cfg.maxContextWords) == FieldStatus::Invalid)
        cfg.maxContextWords = 0;
    double maxDistance = cfg.maxDistance;
    if (getNumber(body, "maxDistance", maxDistance) == FieldStatus::Invalid)
        maxDistance = -1;
    cfg.maxDistance = static_cast<float>(maxDistance);
    std::string why;
    if (!validateRetrievalConfig(cfg, &why)) {
        sendError(res, 400, err::InvalidArgument, why);
        return false;
    }
    return parseFilter(body, docDB, filter, res);
}

// Embeds `text`; on failure sends 503 and returns false.
static bool embedOrFail(OllamaClient &ollama, const std::string &text, std::vector<float> &emb,
                        httplib::Response &res)
{
    std::string why;
    emb = ollama.embed(text, &why);
    if (!emb.empty())
        return true;
    sendError(res, 503, err::OllamaError, "Embedding failed: " + why);
    return false;
}

void registerDocumentRoutes(
    httplib::Server &svr,
    DocumentDB &docDB,
    OllamaClient &ollama,
    const ChunkConfig &chunkDefaults,
    const RetrievalConfig &retrievalDefaults)
{
    // Copied: the handlers outlive this call (the arguments may be temporaries).
    const ChunkConfig defaults = chunkDefaults;
    const RetrievalConfig retrieval = retrievalDefaults;

    // POST /doc/insert  {"title":"...","text":"...",
    //                    optional: "sourceType","originalFile","chunkWords","overlapWords",
    //                              "chunkStrategy" ("words", "sentences" or "paragraphs")}
    // Chunks the text, embeds each chunk via Ollama, stores in DocumentDB
    svr.Post("/doc/insert", [&, defaults](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        Json body;
        if (!parseJsonBody(req, res, body))
            return;
        std::string title, text;
        if (getString(body, "title", title) != FieldStatus::Ok || title.empty() ||
            getString(body, "text", text) != FieldStatus::Ok || text.empty()) {
            sendError(res, 400, err::InvalidArgument, "need title and text (non-empty strings)");
            return;
        }

        DocumentDB::DocMeta meta;
        meta.title = title;
        auto st = getString(body, "sourceType", meta.sourceType);
        if (st == FieldStatus::Invalid ||
            (st == FieldStatus::Ok && (meta.sourceType.empty() || meta.sourceType.size() > kMaxSourceTypeLen))) {
            sendError(res, 400, err::InvalidArgument,
                      "\"sourceType\" must be a string of 1 to " + std::to_string(kMaxSourceTypeLen) + " characters");
            return;
        }
        if (st == FieldStatus::Missing)
            meta.sourceType = "text";
        if (getString(body, "originalFile", meta.originalFile) == FieldStatus::Invalid ||
            meta.originalFile.size() > kMaxFileNameLen) {
            sendError(res, 400, err::InvalidArgument,
                      "\"originalFile\" must be a string of at most " + std::to_string(kMaxFileNameLen) + " bytes");
            return;
        }

        ChunkConfig cfg = defaults;
        std::string why;
        if (getInt(body, "chunkWords", cfg.words) == FieldStatus::Invalid ||
            getInt(body, "overlapWords", cfg.overlap) == FieldStatus::Invalid) {
            sendError(res, 400, err::InvalidArgument, "\"chunkWords\" and \"overlapWords\" must be integers");
            return;
        }
        std::string strategy;
        auto ss = getString(body, "chunkStrategy", strategy);
        if (ss == FieldStatus::Invalid || (ss == FieldStatus::Ok && !parseChunkStrategy(strategy, cfg.strategy))) {
            sendError(res, 400, err::InvalidArgument,
                      "\"chunkStrategy\" must be \"words\", \"sentences\" or \"paragraphs\"");
            return;
        }
        if (!validateChunkConfig(cfg, &why)) {
            sendError(res, 400, err::InvalidArgument, why);
            return;
        }

        auto chunks = chunkText(text, cfg);
        if (chunks.empty()) {   // whitespace-only text: nothing to embed
            sendError(res, 400, err::InvalidArgument, "\"text\" contains no words");
            return;
        }

        // Embed every chunk before storing any, so a failure mid-document
        // does not leave a partially ingested document behind.
        std::vector<std::vector<float>> embs;
        for (int i = 0; i < (int)chunks.size(); i++) {
            std::string why;
            auto emb = ollama.embed(chunks[i], &why);
            if (emb.empty()) {
                sendError(res, 503, err::OllamaError,
                          "Embedding failed for chunk " + std::to_string(i + 1) + "/" +
                          std::to_string(chunks.size()) + ": " + why +
                          ". Nothing was stored. Check that Ollama is running and that "
                          "'ollama pull nomic-embed-text' has been done.");
                return;
            }
            embs.push_back(std::move(emb));
        }

        if (rejectDimMismatch(docDB, embs[0].size(), res))
            return;

        std::vector<DocumentDB::NewChunk> batch;
        for (int i = 0; i < (int)chunks.size(); i++) {
            std::string chunkTitle = (chunks.size() > 1)
                ? title + " [" + std::to_string(i+1) + "/" + std::to_string(chunks.size()) + "]"
                : title;
            batch.push_back({chunkTitle, chunks[i], std::move(embs[i])});
        }

        // All chunks in one transaction: a storage failure stores none of them.
        std::vector<int> ids;
        if (!docDB.insertBatch(batch, ids, meta)) {
            sendError(res, 500, err::StorageError,
                      "failed to persist document; none of its " + std::to_string(chunks.size()) +
                      " chunk(s) were stored");
            return;
        }

        sendJson(res, {{"ids", ids},
                       {"docId", ids[0]},
                       {"chunks", chunks.size()},
                       {"dims", docDB.getDims()},
                       {"chunkWords", cfg.words},
                       {"overlapWords", cfg.overlap},
                       {"chunkStrategy", chunkStrategyName(cfg.strategy)}}); });

    // POST /doc/bulk-delete {"ids":[chunk ids], "docIds":[document ids]}
    // Removes the chunks plus every chunk of the documents, all or nothing:
    // if any id does not exist, 404 and nothing is deleted.
    svr.Post("/doc/bulk-delete", [&](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        Json body;
        if (!parseJsonBody(req, res, body))
            return;
        std::vector<int> ids, docIds;
        auto si = getIntArray(body, "ids", ids);
        auto sd = getIntArray(body, "docIds", docIds);
        if (si == FieldStatus::Invalid || sd == FieldStatus::Invalid ||
            ids.size() + docIds.size() == 0 || ids.size() + docIds.size() > (size_t)kMaxBulkDelete) {
            sendError(res, 400, err::InvalidArgument,
                      "need \"ids\" and/or \"docIds\": arrays of integers, 1 to " +
                      std::to_string(kMaxBulkDelete) + " in total");
            return;
        }

        auto report = docDB.removeBatch(ids, docIds);
        if (!report.missingIds.empty() || !report.missingDocIds.empty()) {
            sendJson(res, {{"error", "some ids do not exist; nothing was deleted"},
                           {"code", err::NotFound},
                           {"missingIds", report.missingIds},
                           {"missingDocIds", report.missingDocIds}},
                     404);
            return;
        }
        if (report.storageFailed) {
            sendError(res, 500, err::StorageError, "failed to delete from storage; nothing was deleted");
            return;
        }
        sendJson(res, {{"deleted", report.removed}, {"count", report.removed.size()}}); });

    // GET /doc/count
    svr.Get("/doc/count", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        sendJson(res, {{"documents", docDB.documentCount()}, {"chunks", docDB.size()}}); });

    // GET /doc/documents?offset=0&limit=50  -> one entry per document
    svr.Get("/doc/documents", [&](const httplib::Request &req, httplib::Response &res)
            {
        cors(res);
        Page page;
        if (!parsePage(req, res, page, 50))
            return;
        auto docs = docDB.documents();
        size_t begin = std::min(docs.size(), (size_t)page.offset);
        size_t end = std::min(docs.size(), begin + (size_t)page.limit);

        Json out = Json::array();
        for (size_t i = begin; i < end; i++) {
            const auto &d = docs[i];
            out.push_back({{"docId", d.docId},
                           {"title", d.title},
                           {"sourceType", d.sourceType},
                           {"originalFile", d.originalFile},
                           {"createdAt", d.createdAt.empty() ? Json(nullptr) : Json(d.createdAt)},
                           {"chunks", d.chunkCount},
                           {"chunkIds", d.chunkIds}});
        }
        sendJson(res, {{"documents", out},
                       {"total", docs.size()},
                       {"offset", page.offset},
                       {"limit", page.limit}}); });

    // DELETE /doc/delete/123
    svr.Delete(R"(/doc/delete/(\d+))", [&](const httplib::Request &req, httplib::Response &res)
               {
        cors(res);
        int id;
        if (!parseIntStrict(req.matches[1], id)) {
            sendError(res, 400, err::InvalidArgument, "invalid id");
            return;
        }
        if (!docDB.contains(id)) {
            sendError(res, 404, err::NotFound, "document " + std::to_string(id) + " not found");
            return;
        }
        if (!docDB.remove(id)) {
            sendError(res, 500, err::StorageError,
                      "failed to delete document " + std::to_string(id) + " from storage");
            return;
        }
        sendJson(res, {{"ok", true}}); });

    // GET /doc/list?offset=0&limit=100  (legacy: bare array of chunks, ordered
    // by id; without offset/limit returns everything; total in X-Total-Count)
    svr.Get("/doc/list", [&](const httplib::Request &req, httplib::Response &res)
            {
        cors(res);
        Page page;
        if (!parsePage(req, res, page))
            return;
        auto all = docDB.all();
        size_t begin = std::min(all.size(), (size_t)page.offset);
        size_t end = page.limit ? std::min(all.size(), begin + (size_t)page.limit) : all.size();

        Json docs = Json::array();
        for (size_t i = begin; i < end; i++) {
            const auto &d = all[i];
            std::string preview = utf8Truncate(d.text, 120);
            if (preview.size() < d.text.size()) preview += "…";
            Json item = {{"id", d.id},
                         {"title", d.title},
                         {"preview", preview},
                         {"words", (int)std::count(d.text.begin(), d.text.end(), ' ') + 1}};
            item.update(chunkMeta(d));
            docs.push_back(std::move(item));
        }
        res.set_header("X-Total-Count", std::to_string(all.size()));
        sendJson(res, docs); });

    // POST /doc/search {"question":"...", optional "k":3, "maxDistance":0.5,
    //                   "filter":{"docIds":[1,4], "sourceTypes":["pdf"]}}
    // Fast retrieval for the UI visualizer
    svr.Post("/doc/search", [&, retrieval](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        std::string question;
        RetrievalConfig cfg;
        SearchFilter filter;
        if (!parseQuestion(req, retrieval, docDB, question, cfg, filter, res))
            return;

        std::vector<float> qEmb;
        if (!embedOrFail(ollama, question, qEmb, res))
            return;
        if (rejectDimMismatch(docDB, qEmb.size(), res))
            return;

        // Same retrieval as /doc/ask, duplicates removed; no word budget
        // because no chunk text is returned.
        Json contexts = Json::array();
        for (auto &[dist, doc] : retrieveContext(docDB, qEmb, cfg, false, filter).hits)
            contexts.push_back({{"id", doc.id},
                                {"title", doc.title},
                                {"distance", roundTo(dist, 4)},
                                {"docId", doc.docId},
                                {"docTitle", doc.docTitle}});
        sendJson(res, {{"contexts", contexts},
                       {"k", cfg.k},
                       {"maxDistance", roundTo(cfg.maxDistance, 4)},
                       {"filter", filterJson(filter)}}); });

    // POST /doc/ask  {"question":"...", optional "k":3, "maxDistance":0.5, "maxContextWords":1500,
    //                 "filter":{"docIds":[1,4], "sourceTypes":["pdf"]}}
    // Full RAG pipeline: embed → retrieve → generate
    svr.Post("/doc/ask", [&, retrieval](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        std::string question;
        RetrievalConfig cfg;
        SearchFilter filter;
        if (!parseQuestion(req, retrieval, docDB, question, cfg, filter, res))
            return;

        // Step 1: embed the question
        std::vector<float> qEmb;
        if (!embedOrFail(ollama, question, qEmb, res))
            return;

        // Step 2: retrieve the top-k chunks within maxDistance, without
        // near duplicates and within the context word budget
        if (rejectDimMismatch(docDB, qEmb.size(), res))
            return;
        ContextSelection sel = retrieveContext(docDB, qEmb, cfg, true, filter);
        const auto &hits = sel.hits;

        // Step 3: build prompt (chunks become numbered sources [1], [2], ...)
        std::string prompt = buildRagPrompt(question, hits);

        // Step 4: generate answer
        std::string why;
        auto answer = ollama.generate(prompt, &why);
        if (!why.empty()) {
            sendError(res, 503, err::OllamaError, "Answer generation failed: " + why);
            return;
        }

        // Step 5: return everything. contexts[i] is source [i+1] in the
        // answer; "citations" lists the source numbers the answer cites.
        Json contexts = Json::array();
        for (size_t i = 0; i < hits.size(); i++) {
            const auto &[dist, doc] = hits[i];
            contexts.push_back({{"id", doc.id},
                                {"title", doc.title},
                                {"text", doc.text},
                                {"distance", roundTo(dist, 4)},
                                {"docId", doc.docId},
                                {"docTitle", doc.docTitle},
                                {"source", i + 1}});
        }
        Json citations = Json::array();
        for (int n : parseCitations(answer))
            if (n >= 1 && n <= (int)hits.size())
                citations.push_back(n);
        sendJson(res, {{"answer", answer},
                       {"model", ollama.genModel},
                       {"contexts", contexts},
                       {"citations", citations},
                       {"docCount", docDB.size()},
                       {"k", cfg.k},
                       {"maxDistance", roundTo(cfg.maxDistance, 4)},
                       {"maxContextWords", cfg.maxContextWords},
                       {"filter", filterJson(filter)},
                       {"context", {{"words", sel.words},
                                    {"duplicatesDropped", sel.duplicatesDropped},
                                    {"droppedForBudget", sel.droppedForBudget},
                                    {"truncated", sel.truncated}}}}); });
}
