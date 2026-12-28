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
    // reject terms: mentions the document's figure but contradicts it
    CHECK(!answerMatches("Roughly 36 to 38 ATP, not 30 to 32 as the context says.", {"30|32"}, {"36|38"}));
    CHECK(answerMatches("Roughly 30 to 32 ATP.", {"30|32"}, {"36|38"}));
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

TEST(rag_prompt_with_sources) {
    DocItem a;
    a.title = "TCP [1/2]";
    a.text = "SYN, SYN-ACK, ACK.";
    DocItem b;
    b.title = "UDP";
    b.text = "No handshake.";
    std::string expected =
        "You are a helpful assistant answering questions about the user's documents. "
        "The numbered sources below are excerpts from those documents. They are the authority on "
        "what the documents say: if a source disagrees with what you know, follow the source.\n\n"
        "Rules:\n"
        "- Answer the question directly and concisely, using the facts in the sources.\n"
        "- After each fact taken from a source, cite the source number in square brackets, like [1] or [2].\n"
        "- If the sources do not contain the answer, say that the documents do not cover it. "
        "Do not make up an answer.\n\n"
        "Sources:\n"
        "[1] TCP [1/2]:\nSYN, SYN-ACK, ACK.\n\n"
        "[2] UDP:\nNo handshake.\n\n"
        "Question: How does TCP connect?\n\n"
        "Answer:";
    CHECK_EQ(buildRagPrompt("How does TCP connect?", {{0.1f, a}, {0.4f, b}}), expected);
}

TEST(rag_prompt_without_sources) {
    // Nothing relevant retrieved: a plain question, no empty "Sources:" block.
    CHECK_EQ(buildRagPrompt("Q", {}),
             std::string("You are a helpful assistant. Answer the user's question directly and concisely.\n\n"
                         "Question: Q\n\nAnswer:"));
}

static std::pair<float, DocItem> hit(int id, const std::string& text, float dist = 0.1f) {
    DocItem d;
    d.id = id;
    d.title = "t" + std::to_string(id);
    d.text = text;
    return {dist, d};
}

static std::string words(int n, const std::string& w = "w") {
    std::string s;
    for (int i = 0; i < n; i++) s += (i ? " " : "") + w + std::to_string(i);
    return s;
}

TEST(rag_near_duplicate_detection) {
    std::string base = "Plants turn sunlight water and carbon dioxide into sugar and oxygen in their leaves";
    CHECK(isNearDuplicate(base, base));
    CHECK(isNearDuplicate(base, "  Plants turn sunlight\nwater and carbon dioxide into sugar and oxygen in their leaves "));
    CHECK(isNearDuplicate(base, base + " every day"));         // one is contained in the other
    CHECK(!isNearDuplicate(base, "Cells release the energy stored in glucose through cellular respiration steps"));
    CHECK(!isNearDuplicate(words(40, "a"), words(40, "b")));
    // Half the text shared (overlapping chunks) is not a duplicate.
    CHECK(!isNearDuplicate(words(40), words(40).substr(words(20).size() + 1) + " " + words(20, "x")));
    CHECK(isNearDuplicate("Yes.", "Yes."));                    // short texts: exact match only
    CHECK(!isNearDuplicate("Yes.", "No."));
    CHECK(!isNearDuplicate("", "text"));
}

TEST(rag_select_context_drops_duplicates_and_backfills) {
    std::string a = words(30, "a"), b = words(30, "b"), c = words(30, "c");
    ContextSelection s = selectContext({hit(1, a), hit(2, a), hit(3, b), hit(4, c)}, 3, 0);
    CHECK_EQ(s.hits.size(), size_t(3));
    CHECK_EQ(s.hits[0].second.id, 1);
    CHECK_EQ(s.hits[1].second.id, 3);                         // copy skipped, next chunk fills in
    CHECK_EQ(s.hits[2].second.id, 4);
    CHECK_EQ(s.duplicatesDropped, 1);
    CHECK_EQ(s.words, 90);
    CHECK(!s.truncated);

    CHECK(selectContext({}, 3, 0).hits.empty());
    CHECK_EQ(selectContext({hit(1, a), hit(2, b)}, 1, 0).hits.size(), size_t(1));
}

TEST(rag_select_context_word_budget) {
    std::string a = words(60, "a"), b = words(60, "b"), c = words(10, "c");
    // 60 + 60 > 100: the second chunk does not fit, and the smaller third one
    // is not pulled ahead of it (rank order is kept).
    ContextSelection s = selectContext({hit(1, a), hit(2, b), hit(3, c)}, 3, 100);
    CHECK_EQ(s.hits.size(), size_t(1));
    CHECK_EQ(s.droppedForBudget, 2);
    CHECK_EQ(s.words, 60);
    CHECK(!s.truncated);

    ContextSelection all = selectContext({hit(1, a), hit(2, b), hit(3, c)}, 3, 130);
    CHECK_EQ(all.hits.size(), size_t(3));
    CHECK_EQ(all.words, 130);
    CHECK_EQ(all.droppedForBudget, 0);

    // A first chunk longer than the whole budget is cut, never dropped.
    ContextSelection cut = selectContext({hit(1, words(250)), hit(2, b)}, 2, 100);
    CHECK_EQ(cut.hits.size(), size_t(1));
    CHECK(cut.truncated);
    CHECK_EQ(cut.words, 100);
    CHECK(cut.hits[0].second.text == words(100) + " [...]");
    CHECK_EQ(cut.droppedForBudget, 1);
}

TEST(rag_retrieve_context_from_db) {
    DocumentDB db;
    std::string a = words(30, "a"), b = words(30, "b");
    db.insert("A", a, {1.0f, 0.0f});
    db.insert("A again", a, {0.99f, 0.05f});                 // duplicate upload
    db.insert("B", b, {0.9f, 0.3f});
    db.insert("far", words(30, "z"), {0.0f, 1.0f});          // distance 1.0, beyond 0.5
    RetrievalConfig cfg;
    cfg.k = 2;
    ContextSelection s = retrieveContext(db, {1.0f, 0.0f}, cfg, true);
    CHECK_EQ(s.hits.size(), size_t(2));
    CHECK_EQ(s.hits[0].second.title, std::string("A"));
    CHECK_EQ(s.hits[1].second.title, std::string("B"));      // found because 2k candidates are searched
    CHECK_EQ(s.duplicatesDropped, 1);

    cfg.k = 3;
    cfg.maxContextWords = 100;
    CHECK_EQ(retrieveContext(db, {1.0f, 0.0f}, cfg, true).hits.size(), size_t(2));   // "far" is filtered by distance
    ContextSelection noBudget = retrieveContext(db, {1.0f, 0.0f}, {3, 2.0f, kMinContextWords}, false);
    CHECK_EQ(noBudget.hits.size(), size_t(3));                // /doc/search: no word budget

    SearchFilter onlyFar;                                     // insert() gives each chunk its own docId
    onlyFar.docIds = {4};
    ContextSelection scoped = retrieveContext(db, {1.0f, 0.0f}, {3, 2.0f, 1500}, true, onlyFar);
    CHECK_EQ(scoped.hits.size(), size_t(1));
    CHECK_EQ(scoped.hits[0].second.title, std::string("far"));
}

TEST(rag_parse_citations) {
    CHECK((parseCitations("Oxygen [1].") == std::vector<int>{1}));
    CHECK((parseCitations("A [2] and B [1][2], see [1, 3].") == std::vector<int>{2, 1, 3}));
    CHECK((parseCitations("[3,4]") == std::vector<int>{3, 4}));
    CHECK(parseCitations("No sources here.").empty());
    CHECK(parseCitations("[note] [1a] [] [ ] [-1]").empty());
    CHECK((parseCitations("In [2010] Spain won") == std::vector<int>{2010}));   // caller range-checks
    CHECK(parseCitations("unclosed [1").empty());
    CHECK(parseCitations("[12345678901234567890]").empty());   // absurd numbers skipped, no overflow
}

TEST(eval_abstention_detection) {
    CHECK(abstains("The documents do not mention the production server."));
    CHECK(abstains("The handbook doesn't specify who the operations lead is."));
    CHECK(abstains("The handbook doesn\xE2\x80\x99t say."));   // curly apostrophe
    CHECK(abstains("There is no information about that in the sources."));
    CHECK(abstains("That is not covered by the documents."));
    CHECK(abstains("I don't have information about the programming languages used."));
    CHECK(abstains("I couldn't find any information on the current number of employees."));
    CHECK(!abstains("The staging server is called heron-02 [1]."));
    CHECK(!abstains("Sprints last three weeks."));
}

TEST(eval_same_text_and_word_count) {
    CHECK(sameText("Hello  World\n", " hello world"));
    CHECK(!sameText("hello world", "hello world!"));
    CHECK(sameText("", "   "));
    CHECK_EQ(collapseSpace("  a\n\n b\tc  "), std::string("a b c"));
    CHECK_EQ(collapseSpace(""), std::string(""));
    CHECK_EQ(wordCount(""), 0);
    CHECK_EQ(wordCount("  one two\n three "), 3);
}
