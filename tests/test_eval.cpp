// Tests: RAG evaluation metrics (eval/rag_metrics.h) and the shared RAG prompt.

#include "test_framework.h"

#include "rag.h"
#include "rag_metrics.h"

using namespace rageval;

TEST(eval_term_matching) {
    CHECK(containsCI("The SYN segment", "syn"));
    CHECK(termMatches("about 4 hours", "4|four"));
    CHECK(termMatches("FOUR hours", "4|four"));
    CHECK(!termMatches("three hours", "4|four"));
    CHECK(!termMatches("anything", ""));
    CHECK(termMatches("x", "|x"));   // empty alternatives are ignored
    CHECK(answerMatches("SYN, SYN-ACK and ACK", {"SYN", "ACK"}));
    CHECK(!answerMatches("SYN only", {"SYN", "FIN"}));
    CHECK(answerMatches("whatever", {}));
}

TEST(eval_rank_metrics) {
    CHECK_EQ(reciprocalRank({}), 0.0);
    CHECK_EQ(reciprocalRank({false, false}), 0.0);
    CHECK_EQ(reciprocalRank({true, true}), 1.0);
    CHECK_EQ(reciprocalRank({false, false, true}), 1.0 / 3);
    CHECK_EQ(precision({}), 0.0);
    CHECK_EQ(precision({true, false, true, true}), 0.75);
    CHECK_EQ(overlapRecall({1, 2, 3}, {}), 1.0);
    CHECK_EQ(overlapRecall({1, 9}, {1, 2}), 0.5);
    CHECK_EQ(overlapRecall({}, {4}), 0.0);
}

TEST(eval_summarize_nearest_rank) {
    Stats e = summarize({});
    CHECK_EQ(e.n, 0u);
    Stats s = summarize({5, 1, 4, 2, 3});
    CHECK_EQ(s.min, 1.0);
    CHECK_EQ(s.max, 5.0);
    CHECK_EQ(s.mean, 3.0);
    CHECK_EQ(s.p50, 3.0);
    CHECK_EQ(s.p95, 5.0);
    std::vector<double> hundred;
    for (int i = 1; i <= 100; i++) hundred.push_back(i);
    CHECK_EQ(summarize(hundred).p95, 95.0);
    CHECK_EQ(summarize(hundred).p50, 50.0);
    CHECK_EQ(summarize({7}).p95, 7.0);
}

TEST(rag_prompt_is_unchanged_by_refactor) {
    // Exactly what /doc/ask built inline before it moved to buildRagPrompt().
    DocItem a;
    a.title = "TCP [1/2]";
    a.text = "SYN, SYN-ACK, ACK.";
    DocItem b;
    b.title = "UDP";
    b.text = "No handshake.";
    std::string expected =
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
        "Just answer the question naturally.\n\n"
        "Context:\n"
        "[1] TCP [1/2]:\nSYN, SYN-ACK, ACK.\n\n"
        "[2] UDP:\nNo handshake.\n\n"
        "Question: How does TCP connect?\n\n"
        "Answer:";
    CHECK_EQ(buildRagPrompt("How does TCP connect?", {{0.1f, a}, {0.4f, b}}), expected);
    CHECK(buildRagPrompt("Q", {}).find("Context:\nQuestion: Q") != std::string::npos);
}
