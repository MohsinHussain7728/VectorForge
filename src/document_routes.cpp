#include "document_routes.h"

#include "chunker.h"
#include "json_utils.h"

#include <sstream>
#include <iomanip>
#include <algorithm>

// If stored documents use a different embedding size than `embDims` (the
// embedding model was changed), answer 409 and return true.
static bool rejectDimMismatch(DocumentDB &docDB, size_t embDims, httplib::Response &res)
{
    int stored = docDB.getDims();
    if (docDB.size() == 0 || stored == (int)embDims)
        return false;
    res.status = 409;
    res.set_content(
        "{\"error\":" + jS("Embedding model returned " + std::to_string(embDims)
            + " dims but stored documents use " + std::to_string(stored)
            + ". Switch back to the original embedding model, or delete the existing documents first.") + "}",
        "application/json");
    return true;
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
        auto title = extractStr(req.body, "title");
        auto text  = extractStr(req.body, "text");
        if (title.empty() || text.empty()) {
            res.set_content("{\"error\":\"need title and text\"}", "application/json"); return;
        }

        auto chunks = chunkText(text, 250, 30);
        std::vector<int> ids;

        // Embed every chunk before storing any, so a failure mid-document
        // does not leave a partially ingested document behind.
        std::vector<std::vector<float>> embs;
        for (int i = 0; i < (int)chunks.size(); i++) {
            std::string why;
            auto emb = ollama.embed(chunks[i], &why);
            if (emb.empty()) {
                res.status = 503;
                res.set_content(
                    "{\"error\":" + jS("Embedding failed for chunk " + std::to_string(i + 1) + "/"
                        + std::to_string(chunks.size()) + ": " + why
                        + ". Nothing was stored. Check that Ollama is running and that "
                          "'ollama pull nomic-embed-text' has been done.") + "}",
                    "application/json");
                return;
            }
            embs.push_back(std::move(emb));
        }

        if (rejectDimMismatch(docDB, embs[0].size(), res))
            return;

        for (int i = 0; i < (int)chunks.size(); i++) {
            std::string chunkTitle = (chunks.size() > 1)
                ? title + " [" + std::to_string(i+1) + "/" + std::to_string(chunks.size()) + "]"
                : title;
            int id = docDB.insert(chunkTitle, chunks[i], embs[i]);
            if (id < 0) {
                res.status = 500;
                res.set_content("{\"error\":\"failed to persist document chunk\"}",
                                "application/json");
                return;
            }
            ids.push_back(id);
        }

        std::ostringstream ss;
        ss << "{\"ids\":[";
        for (size_t i = 0; i < ids.size(); i++) { if (i) ss << ','; ss << ids[i]; }
        ss << "],\"chunks\":" << chunks.size()
           << ",\"dims\":"    << docDB.getDims() << '}';
        res.set_content(ss.str(), "application/json"); });

    // DELETE /doc/delete/123
    svr.Delete(R"(/doc/delete/(\d+))", [&](const httplib::Request &req, httplib::Response &res)
               {
        cors(res);
        int id  = std::stoi(req.matches[1]);
        bool ok = docDB.remove(id);
        res.set_content("{\"ok\":" + std::string(ok ? "true" : "false") + "}",
                        "application/json"); });

    // GET /doc/list
    svr.Get("/doc/list", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        auto docs = docDB.all();
        std::ostringstream ss; ss << '[';
        for (size_t i = 0; i < docs.size(); i++) {
            if (i) ss << ',';
            // Truncate text preview to 120 chars
            std::string preview = docs[i].text.substr(0, 120);
            if (docs[i].text.size() > 120) preview += "…";
            ss << "{\"id\":" << docs[i].id
               << ",\"title\":" << jS(docs[i].title)
               << ",\"preview\":" << jS(preview)
               << ",\"words\":"  << (int)std::count(docs[i].text.begin(), docs[i].text.end(), ' ') + 1
               << '}';
        }
        ss << ']';
        res.set_content(ss.str(), "application/json"); });

    // POST /doc/search {"question":"...","k":3}
    // Fast retrieval for the UI visualizer
    svr.Post("/doc/search", [&](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        auto question = extractStr(req.body, "question");
        int  k        = extractInt(req.body, "k", 3);
        if (question.empty()) {
            res.set_content("{\"error\":\"need question\"}", "application/json"); return;
        }

        std::string why;
        auto qEmb = ollama.embed(question, &why);
        if (qEmb.empty()) {
            res.status = 503;
            res.set_content("{\"error\":" + jS("Embedding failed: " + why) + "}", "application/json");
            return;
        }

        if (rejectDimMismatch(docDB, qEmb.size(), res))
            return;

        auto hits = docDB.search(qEmb, k);

        std::ostringstream ss;
        ss << "{\"contexts\":[";
        for (size_t i = 0; i < hits.size(); i++) {
            if (i) ss << ',';
            ss << "{\"id\":"       << hits[i].second.id
               << ",\"title\":"    << jS(hits[i].second.title)
               << ",\"distance\":" << std::fixed << std::setprecision(4) << hits[i].first << '}';
        }
        ss << "]}";
        res.set_content(ss.str(), "application/json"); });

    // POST /doc/ask  {"question":"...","k":3}
    // Full RAG pipeline: embed → retrieve → generate
    svr.Post("/doc/ask", [&](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        auto question = extractStr(req.body, "question");
        int  k        = extractInt(req.body, "k", 3);
        if (question.empty()) {
            res.set_content("{\"error\":\"need question\"}", "application/json"); return;
        }

        // Step 1: embed the question
        std::string why;
        auto qEmb = ollama.embed(question, &why);
        if (qEmb.empty()) {
            res.status = 503;
            res.set_content("{\"error\":" + jS("Embedding failed: " + why) + "}", "application/json");
            return;
        }

        // Step 2: retrieve top-k relevant chunks
        if (rejectDimMismatch(docDB, qEmb.size(), res))
            return;

        auto hits = docDB.search(qEmb, k);

        // Step 3: build prompt
        std::ostringstream ctx;
        for (int i = 0; i < (int)hits.size(); i++) {
            ctx << "[" << (i+1) << "] " << hits[i].second.title << ":\n"
                << hits[i].second.text << "\n\n";
        }
        std::string prompt =
            "You are a helpful assistant. Answer the user's question directly. "
            "Use the provided context if it contains relevant information. "
            "If it doesn't, just use your own general knowledge. "
            "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
            "Just answer the question naturally.\n\n"
            "Context:\n" + ctx.str() +
            "Question: " + question + "\n\n"
            "Answer:";

        // Step 4: generate answer
        auto answer = ollama.generate(prompt);

        // Step 5: return everything
        std::ostringstream ss;
        ss << "{\"answer\":" << jS(answer)
           << ",\"model\":"  << jS(ollama.genModel)
           << ",\"contexts\":[";
        for (size_t i = 0; i < hits.size(); i++) {
            if (i) ss << ',';
            ss << "{\"id\":"       << hits[i].second.id
               << ",\"title\":"    << jS(hits[i].second.title)
               << ",\"text\":"     << jS(hits[i].second.text)
               << ",\"distance\":" << std::fixed << std::setprecision(4) << hits[i].first << '}';
        }
        ss << "],\"docCount\":" << docDB.size() << '}';
        res.set_content(ss.str(), "application/json"); });
}