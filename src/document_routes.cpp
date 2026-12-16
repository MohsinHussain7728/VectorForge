#include "document_routes.h"

#include "chunker.h"
#include "json_utils.h"

#include <algorithm>

static const int kMaxDocK = 50;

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

// Validates {"question":"...","k":n} for /doc/search and /doc/ask;
// on error sends 400 and returns false.
static bool parseQuestion(const httplib::Request &req, std::string &question, int &k,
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
    k = 3;
    auto st = getInt(body, "k", k);
    if (st == FieldStatus::Invalid || (st == FieldStatus::Ok && (k < 1 || k > kMaxDocK))) {
        sendError(res, 400, err::InvalidArgument, "\"k\" must be an integer from 1 to " + std::to_string(kMaxDocK));
        return false;
    }
    return true;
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
    OllamaClient &ollama)
{
    // POST /doc/insert  {"title":"...","text":"..."}
    // Chunks the text, embeds each chunk via Ollama, stores in DocumentDB
    svr.Post("/doc/insert", [&](const httplib::Request &req, httplib::Response &res)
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

        auto chunks = chunkText(text, 250, 30);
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
        if (!docDB.insertBatch(batch, ids)) {
            sendError(res, 500, err::StorageError,
                      "failed to persist document; none of its " + std::to_string(chunks.size()) +
                      " chunk(s) were stored");
            return;
        }

        sendJson(res, {{"ids", ids},
                       {"chunks", chunks.size()},
                       {"dims", docDB.getDims()}}); });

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

    // GET /doc/list  (legacy: bare array)
    svr.Get("/doc/list", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        Json docs = Json::array();
        for (auto &d : docDB.all()) {
            std::string preview = utf8Truncate(d.text, 120);
            if (preview.size() < d.text.size()) preview += "…";
            docs.push_back({{"id", d.id},
                            {"title", d.title},
                            {"preview", preview},
                            {"words", (int)std::count(d.text.begin(), d.text.end(), ' ') + 1}});
        }
        sendJson(res, docs); });

    // POST /doc/search {"question":"...","k":3}
    // Fast retrieval for the UI visualizer
    svr.Post("/doc/search", [&](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        std::string question;
        int k;
        if (!parseQuestion(req, question, k, res))
            return;

        std::vector<float> qEmb;
        if (!embedOrFail(ollama, question, qEmb, res))
            return;
        if (rejectDimMismatch(docDB, qEmb.size(), res))
            return;

        Json contexts = Json::array();
        for (auto &[dist, doc] : docDB.search(qEmb, k))
            contexts.push_back({{"id", doc.id},
                                {"title", doc.title},
                                {"distance", roundTo(dist, 4)}});
        sendJson(res, {{"contexts", contexts}}); });

    // POST /doc/ask  {"question":"...","k":3}
    // Full RAG pipeline: embed → retrieve → generate
    svr.Post("/doc/ask", [&](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        std::string question;
        int k;
        if (!parseQuestion(req, question, k, res))
            return;

        // Step 1: embed the question
        std::vector<float> qEmb;
        if (!embedOrFail(ollama, question, qEmb, res))
            return;

        // Step 2: retrieve top-k relevant chunks
        if (rejectDimMismatch(docDB, qEmb.size(), res))
            return;
        auto hits = docDB.search(qEmb, k);

        // Step 3: build prompt
        std::string ctx;
        for (int i = 0; i < (int)hits.size(); i++)
            ctx += "[" + std::to_string(i + 1) + "] " + hits[i].second.title + ":\n" +
                   hits[i].second.text + "\n\n";
        std::string prompt =
            "You are a helpful assistant. Answer the user's question directly. "
            "Use the provided context if it contains relevant information. "
            "If it doesn't, just use your own general knowledge. "
            "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
            "Just answer the question naturally.\n\n"
            "Context:\n" + ctx +
            "Question: " + question + "\n\n"
            "Answer:";

        // Step 4: generate answer
        std::string why;
        auto answer = ollama.generate(prompt, &why);
        if (!why.empty()) {
            sendError(res, 503, err::OllamaError, "Answer generation failed: " + why);
            return;
        }

        // Step 5: return everything
        Json contexts = Json::array();
        for (auto &[dist, doc] : hits)
            contexts.push_back({{"id", doc.id},
                                {"title", doc.title},
                                {"text", doc.text},
                                {"distance", roundTo(dist, 4)}});
        sendJson(res, {{"answer", answer},
                       {"model", ollama.genModel},
                       {"contexts", contexts},
                       {"docCount", docDB.size()}}); });
}
