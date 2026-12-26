#include "rag.h"

std::string buildRagPrompt(const std::string& question,
                           const std::vector<std::pair<float, DocItem>>& hits)
{
    std::string ctx;
    for (int i = 0; i < (int)hits.size(); i++)
        ctx += "[" + std::to_string(i + 1) + "] " + hits[i].second.title + ":\n" +
               hits[i].second.text + "\n\n";
    return
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
        "Just answer the question naturally.\n\n"
        "Context:\n" + ctx +
        "Question: " + question + "\n\n"
        "Answer:";
}
