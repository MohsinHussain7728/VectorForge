// Tests: StorageManager, VectorDB and DocumentDB persistence, restore and
// consistency when SQLite fails. Each test uses its own throwaway DB file.

#include "test_framework.h"

#include "document_db.h"
#include "logger.h"
#include "storage_manager.h"
#include "vector_db.h"

#include <sqlite3.h>

#include <regex>
#include <sstream>
#include <thread>

// Run raw SQL on the DB file through a second connection (to corrupt or
// break the schema underneath StorageManager).
static void rawExec(const std::string& path, const std::string& sql) {
    sqlite3* h = nullptr;
    sqlite3_open(path.c_str(), &h);
    char* err = nullptr;
    int rc = sqlite3_exec(h, sql.c_str(), nullptr, nullptr, &err);
    std::string msg = err ? err : "";
    sqlite3_free(err);
    sqlite3_close(h);
    if (rc != SQLITE_OK) throw vt::Failure{"rawExec failed: " + msg};
}

// A temp DB file that is opened with the schema, and deleted afterwards.
struct TempDb {
    std::string path = vt::tempDbPath("storage");
    StorageManager storage;
    TempDb() {
        CHECK(storage.open(path));
        CHECK(storage.initializeSchema());
    }
    ~TempDb() {
        storage.close();
        vt::removeFile(path);
    }
    // Close and reopen, as a server restart would.
    void reopen() {
        storage.close();
        CHECK(storage.open(path));
        CHECK(storage.initializeSchema());
    }
};

static std::vector<float> emb16(float base) {
    std::vector<float> v(16);
    for (int i = 0; i < 16; i++) v[i] = base + 0.0123456789f * i;
    return v;
}

// ── StorageManager ──────────────────────────────────────────────────

TEST(storage_open_fails_for_missing_directory) {
    StorageManager s;
    CHECK(!s.open(vt::tempDbPath("x") + "_no_such_dir/inner.db"));
}

TEST(storage_schema_init_is_idempotent) {
    TempDb t;
    CHECK(t.storage.initializeSchema());
}

TEST(storage_vector_roundtrip_is_bit_exact) {
    TempDb t;
    VectorItem v{7, "meta \"quoted\"", "cat", {0.1f, -3.14159274f, 1e-7f, 123456.789f}};
    CHECK(t.storage.saveVector(v));
    t.reopen();
    auto all = t.storage.loadVectors();
    CHECK_EQ(all.size(), 1u);
    CHECK_EQ(all[0].id, 7);
    CHECK_EQ(all[0].metadata, v.metadata);
    CHECK_EQ(all[0].category, v.category);
    CHECK(all[0].emb == v.emb);
}

TEST(storage_vector_delete) {
    TempDb t;
    CHECK(t.storage.saveVector({1, "a", "c", {1, 2}}));
    CHECK(t.storage.saveVector({2, "b", "c", {3, 4}}));
    CHECK(t.storage.deleteVector(1));
    auto all = t.storage.loadVectors();
    CHECK_EQ(all.size(), 1u);
    CHECK_EQ(all[0].id, 2);
}

TEST(storage_document_roundtrip_and_delete) {
    TempDb t;
    CHECK(t.storage.saveDocument({3, "Title", "Body text\nline 2", {0.5f, -0.25f, 0.125f}}));
    CHECK(t.storage.saveDocument({4, "Other", "x", {1, 1, 1}}));
    t.reopen();
    auto docs = t.storage.loadDocuments();
    CHECK_EQ(docs.size(), 2u);
    CHECK_EQ(docs[0].title, std::string("Title"));
    CHECK_EQ(docs[0].text, std::string("Body text\nline 2"));
    CHECK((docs[0].emb == std::vector<float>{0.5f, -0.25f, 0.125f}));
    CHECK(t.storage.deleteDocument(3));
    CHECK_EQ(t.storage.loadDocuments().size(), 1u);
}

TEST(storage_document_rows_with_null_or_bad_embedding_are_skipped) {
    TempDb t;
    t.storage.close();
    rawExec(t.path,
            "INSERT INTO documents(id, filename, chunk_text, embedding) VALUES"
            " (1, 'good', 'text', '1,2,3'),"
            " (2, 'bad',  'text', 'abc,def'),"
            " (3, 'empty','text', '');");
    CHECK(t.storage.open(t.path));
    auto docs = t.storage.loadDocuments();
    CHECK_EQ(docs.size(), 1u);
    CHECK_EQ(docs[0].id, 1);
}

TEST(storage_save_fails_cleanly_when_table_missing) {
    TempDb t;
    rawExec(t.path, "DROP TABLE vectors; DROP TABLE documents;");
    CHECK(!t.storage.saveVector({1, "a", "c", {1}}));
    CHECK(!t.storage.saveDocument({1, "a", "b", {1}}));
    CHECK(!t.storage.deleteVector(1));
    CHECK(!t.storage.deleteDocument(1));
    CHECK(t.storage.loadVectors().empty());
    CHECK(t.storage.loadDocuments().empty());
}

TEST(storage_load_vector_row_with_null_text_columns) {
    TempDb t;
    rawExec(t.path, "INSERT INTO vectors(id, metadata, category, embedding) VALUES (1, NULL, NULL, '1,2');");
    auto all = t.storage.loadVectors();   // used to crash: std::string(NULL)
    CHECK_EQ(all.size(), 1u);
    CHECK_EQ(all[0].metadata, std::string(""));
    CHECK_EQ(all[0].category, std::string(""));
}

TEST(storage_load_vector_rows_with_null_or_malformed_embedding_are_skipped) {
    TempDb t;
    rawExec(t.path,
            "INSERT INTO vectors(id, metadata, category, embedding) VALUES"
            " (1, 'good', 'c', '1,2'),"
            " (2, 'bad',  'c', 'abc,1'),"     // used to crash: uncaught std::stof
            " (3, 'null', 'c', NULL);");
    auto all = t.storage.loadVectors();
    CHECK_EQ(all.size(), 1u);
    CHECK_EQ(all[0].id, 1);
}

TEST(storage_methods_before_open_fail_safely) {
    StorageManager s;   // never opened: used to pass NULL sqlite3* to SQLite
    CHECK(!s.initializeSchema());
    CHECK(!s.saveVector({1, "a", "c", {1}}));
    CHECK(!s.deleteVector(1));
    CHECK(s.loadVectors().empty());
    CHECK(!s.saveDocument({1, "a", "b", {1}}));
    CHECK(!s.deleteDocument(1));
    CHECK(s.loadDocuments().empty());
}

TEST(storage_methods_after_failed_open_fail_safely) {
    StorageManager s;
    CHECK(!s.open(vt::tempDbPath("x") + "_no_such_dir/inner.db"));
    CHECK(!s.initializeSchema());
    CHECK(!s.saveVector({1, "a", "c", {1}}));
    CHECK(s.loadVectors().empty());
}

// ── VectorDB ────────────────────────────────────────────────────────

TEST(vectordb_persists_and_restores_all_three_indexes) {
    TempDb t;
    std::vector<int> ids;
    {
        VectorDB db(16, &t.storage);
        ids.push_back(db.insert("a", "x", emb16(0.1f), cosine));
        ids.push_back(db.insert("b", "x", emb16(0.5f), cosine));
        ids.push_back(db.insert("c", "y", emb16(-0.9f), cosine));
    }
    t.reopen();
    VectorDB db(16, &t.storage);
    db.loadFromStorage();
    CHECK_EQ(db.size(), 3u);
    for (std::string algo : {"bruteforce", "kdtree", "hnsw"}) {
        auto out = db.search(emb16(0.5f), 1, "euclidean", algo);
        CHECK_EQ(out.hits.size(), 1u);
        CHECK_EQ(out.hits[0].id, ids[1]);
        CHECK_EQ(out.hits[0].meta, std::string("b"));
    }
    CHECK_EQ(db.insert("d", "x", emb16(0.2f), cosine), ids.back() + 1);   // nextId restored
}

TEST(vectordb_remove_persists_across_restart) {
    TempDb t;
    int id;
    {
        VectorDB db(16, &t.storage);
        id = db.insert("a", "x", emb16(0.1f), cosine);
        db.insert("b", "x", emb16(0.5f), cosine);
        CHECK(db.remove(id));
        CHECK(!db.remove(id));   // second delete reports not found
    }
    t.reopen();
    VectorDB db(16, &t.storage);
    db.loadFromStorage();
    CHECK_EQ(db.size(), 1u);
    for (auto& v : db.all()) CHECK(v.id != id);
}

TEST(vectordb_insert_reports_storage_failure) {
    TempDb t;
    VectorDB db(16, &t.storage);
    rawExec(t.path, "DROP TABLE vectors;");
    int id = db.insert("a", "x", emb16(0.1f), cosine);
    CHECK(id < 0);
    CHECK_EQ(db.size(), 0u);
    CHECK(db.search(emb16(0.1f), 5, "euclidean", "hnsw").hits.empty());
}

TEST(vectordb_failed_insert_does_not_burn_an_id) {
    TempDb t;
    VectorDB db(16, &t.storage);
    rawExec(t.path, "ALTER TABLE vectors RENAME TO vectors_off;");
    CHECK(db.insert("a", "x", emb16(0.1f), cosine) < 0);
    rawExec(t.path, "ALTER TABLE vectors_off RENAME TO vectors;");
    CHECK_EQ(db.insert("b", "x", emb16(0.2f), cosine), 1);
}

TEST(vectordb_remove_keeps_item_when_storage_fails) {
    TempDb t;
    VectorDB db(16, &t.storage);
    int id = db.insert("a", "x", emb16(0.1f), cosine);
    rawExec(t.path, "DROP TABLE vectors;");
    CHECK(!db.remove(id));
    CHECK_EQ(db.size(), 1u);
    for (std::string algo : {"bruteforce", "kdtree", "hnsw"})
        CHECK_EQ(db.search(emb16(0.1f), 1, "euclidean", algo).hits.size(), 1u);
}

TEST(vectordb_restore_skips_wrong_dimension_rows) {
    TempDb t;
    rawExec(t.path,
            "INSERT INTO vectors(id, metadata, category, embedding) VALUES"
            " (1, 'short', 'c', '1,2,3'),"            // 3 dims in a 16-dim DB
            " (2, 'ok', 'c', '" + std::string("0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1") + "');");
    VectorDB db(16, &t.storage);
    db.loadFromStorage();   // a 3-dim item in the KD-tree used to read out of bounds
    CHECK_EQ(db.size(), 1u);
    for (std::string algo : {"bruteforce", "kdtree", "hnsw"})
        CHECK_EQ(db.search(emb16(0.0f), 5, "cosine", algo).hits.size(), 1u);
}

TEST(vectordb_rejects_wrong_dimension_insert_and_query) {
    VectorDB db(16, nullptr);
    CHECK(db.insert("bad", "x", {1, 2, 3}, cosine) < 0);
    CHECK_EQ(db.size(), 0u);
    db.insert("ok", "x", emb16(0.1f), cosine);
    for (std::string algo : {"bruteforce", "kdtree", "hnsw"})
        CHECK(db.search({1, 2, 3}, 5, "euclidean", algo).hits.empty());
    CHECK_EQ(db.benchmark({1, 2, 3}, 5, "cosine").n, 1);
}

// ── DocumentDB ──────────────────────────────────────────────────────

TEST(documentdb_persists_and_restores_ids_dims_and_search) {
    TempDb t;
    {
        DocumentDB d(&t.storage);
        CHECK_EQ(d.insert("A", "alpha", {1, 0, 0}), 1);
        CHECK_EQ(d.insert("B", "beta", {0, 1, 0}), 2);
    }
    t.reopen();
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    CHECK_EQ(d.size(), 2u);
    CHECK_EQ(d.getDims(), 3);
    auto hits = d.search({0, 1, 0.1f}, 1);
    CHECK_EQ(hits.size(), 1u);
    CHECK_EQ(hits[0].second.title, std::string("B"));
    CHECK_EQ(hits[0].second.text, std::string("beta"));
    CHECK_EQ(d.insert("C", "gamma", {0, 0, 1}), 3);   // nextId restored
}

TEST(documentdb_restores_hnsw_path_with_many_docs) {
    TempDb t;
    {
        DocumentDB d(&t.storage);
        for (int i = 0; i < 30; i++) {
            std::vector<float> e(8, 0.01f);
            e[i % 8] = 1.0f + i;   // distinct directions
            d.insert("doc" + std::to_string(i), "t", e);
        }
    }
    t.reopen();
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    CHECK_EQ(d.size(), 30u);
    std::vector<float> q(8, 0.01f);
    q[3] = 5.0f;
    auto hits = d.search(q, 3);   // >= 10 docs -> HNSW
    CHECK(!hits.empty());
    CHECK_EQ(hits[0].second.title.substr(0, 3), std::string("doc"));
}

TEST(documentdb_delete_persists_across_restart) {
    TempDb t;
    {
        DocumentDB d(&t.storage);
        d.insert("A", "a", {1, 0});
        d.insert("B", "b", {0, 1});
        CHECK(d.remove(1));
        CHECK(!d.remove(1));
    }
    t.reopen();
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    CHECK_EQ(d.size(), 1u);
    CHECK_EQ(d.all()[0].id, 2);
}

TEST(documentdb_insert_storage_failure_leaves_memory_unchanged) {
    TempDb t;
    DocumentDB d(&t.storage);
    d.insert("A", "a", {1, 0});
    rawExec(t.path, "DROP TABLE documents;");
    CHECK_EQ(d.insert("B", "b", {0, 1}), -1);
    CHECK_EQ(d.size(), 1u);
}

TEST(documentdb_remove_storage_failure_keeps_item) {
    TempDb t;
    DocumentDB d(&t.storage);
    d.insert("A", "a", {1, 0});
    rawExec(t.path, "DROP TABLE documents;");
    CHECK(!d.remove(1));
    CHECK_EQ(d.size(), 1u);
}

TEST(documentdb_search_filters_by_max_distance) {
    DocumentDB d;   // no storage
    d.insert("near", "n", {1, 0});
    d.insert("far", "f", {-1, 0});
    auto hits = d.search({1, 0.05f}, 5, 0.7f);
    CHECK_EQ(hits.size(), 1u);
    CHECK_EQ(hits[0].second.title, std::string("near"));
}

TEST(documentdb_restore_skips_mixed_dimension_rows) {
    TempDb t;
    rawExec(t.path,
            "INSERT INTO documents(id, filename, chunk_text, embedding) VALUES"
            " (1, 'A', 'a', '1,0,0'),"
            " (2, 'B', 'b', '1,0,0,0,0');");   // different model's size
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    CHECK_EQ(d.size(), 1u);
    CHECK_EQ(d.getDims(), 3);
    CHECK_EQ(d.search({1, 0, 0}, 5).size(), 1u);
}

TEST(documentdb_rejects_mismatched_dimension_insert_and_query) {
    DocumentDB d;
    CHECK_EQ(d.insert("A", "a", {1, 0, 0}), 1);
    CHECK_EQ(d.insert("B", "b", {1, 0}), -1);
    CHECK_EQ(d.insert("C", "c", {}), -1);
    CHECK_EQ(d.size(), 1u);
    CHECK(d.search({1, 0}, 5).empty());          // used to read past the end
    CHECK(d.search({1, 0, 0, 0, 0}, 5).empty());
}

TEST(documentdb_accepts_new_dimension_after_all_deleted) {
    DocumentDB d;
    d.insert("A", "a", {1, 0, 0});
    CHECK(d.remove(1));
    CHECK_EQ(d.insert("B", "b", {1, 0}), 2);
    CHECK_EQ(d.getDims(), 2);
}

TEST(documentdb_empty_search_returns_nothing) {
    DocumentDB d;
    CHECK(d.search({1, 0}, 3).empty());
}

// ── Metadata filters (Sprint 5) ─────────────────────────────────────

// Inserts a one-chunk document and returns its docId.
static int addDoc(DocumentDB& d, const std::string& title, const std::string& type, std::vector<float> emb) {
    std::vector<int> ids;
    CHECK(d.insertBatch({{title, title + " text", std::move(emb)}}, ids, {title, type, ""}));
    return ids.empty() ? -1 : ids[0];
}

TEST(documentdb_filtered_search_finds_low_ranked_document) {
    DocumentDB d;
    for (int i = 0; i < 20; i++)   // 20 chunks closer to the query than the target: HNSW path
        addDoc(d, "near" + std::to_string(i), "text", {1.0f, 0.01f * i});
    int target = addDoc(d, "target", "pdf", {1.0f, 0.6f});
    std::vector<float> q = {1.0f, 0.0f};

    for (const auto& [dist, item] : d.search(q, 3, 0.7f))
        CHECK(item.docId != target);                   // not in the unfiltered top 3

    SearchFilter f;
    f.docIds = {target};
    auto hits = d.search(q, 3, 0.7f, f);
    CHECK_EQ(hits.size(), 1u);
    CHECK_EQ(hits[0].second.docTitle, std::string("target"));
    CHECK(d.search(q, 3, 0.1f, f).empty());            // maxDistance still applies

    SearchFilter pdf;
    pdf.sourceTypes = {"pdf"};
    CHECK_EQ(d.search(q, 5, 0.7f, pdf).size(), 1u);

    SearchFilter both;                                 // both lists must match
    both.docIds = {target};
    both.sourceTypes = {"text"};
    CHECK(d.search(q, 5, 0.7f, both).empty());
}

TEST(documentdb_filtered_search_ranks_nearest_first) {
    DocumentDB d;
    int a = addDoc(d, "a", "md", {1.0f, 0.3f});
    int b = addDoc(d, "b", "md", {1.0f, 0.0f});
    addDoc(d, "c", "text", {1.0f, 0.1f});
    SearchFilter md;
    md.sourceTypes = {"md"};
    auto hits = d.search({1.0f, 0.0f}, 5, 2.0f, md);
    CHECK_EQ(hits.size(), 2u);
    CHECK_EQ(hits[0].second.docId, b);
    CHECK_EQ(hits[1].second.docId, a);
    CHECK(hits[0].first <= hits[1].first);
    CHECK_EQ(d.search({1.0f, 0.0f}, 1, 2.0f, md).size(), 1u);   // k still limits
    CHECK(d.search({1.0f, 0.0f}, 0, 2.0f, md).empty());
    CHECK(d.search({1.0f, 0.0f, 0.0f}, 5, 2.0f, md).empty());    // wrong dimension
}

TEST(documentdb_has_document_and_filter_after_restore) {
    TempDb t;
    int pdfDoc;
    {
        DocumentDB d(&t.storage);
        addDoc(d, "notes", "text", {1, 0});
        pdfDoc = addDoc(d, "manual", "pdf", {0, 1});
        CHECK(d.hasDocument(pdfDoc));
        CHECK(!d.hasDocument(999));
    }
    t.reopen();
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    CHECK(d.hasDocument(pdfDoc));
    SearchFilter f;
    f.sourceTypes = {"pdf"};
    auto hits = d.search({1, 0}, 3, 2.0f, f);
    CHECK_EQ(hits.size(), 1u);
    CHECK_EQ(hits[0].second.docId, pdfDoc);
    CHECK(d.remove(hits[0].second.id));
    CHECK(!d.hasDocument(pdfDoc));
}

// ── Transactions and id safety (Task 5) ─────────────────────────────

// Runs a single-value query through a second connection.
static std::string rawQuery(const std::string& path, const std::string& sql) {
    sqlite3* h = nullptr;
    sqlite3_open(path.c_str(), &h);
    sqlite3_stmt* st = nullptr;
    std::string out = "<error>";
    if (sqlite3_prepare_v2(h, sql.c_str(), -1, &st, nullptr) == SQLITE_OK) {
        if (sqlite3_step(st) == SQLITE_ROW) {
            const unsigned char* t = sqlite3_column_text(st, 0);
            out = t ? reinterpret_cast<const char*>(t) : "";
        }
        sqlite3_finalize(st);
    }
    sqlite3_close(h);
    return out;
}

static int rawCount(const std::string& path, const char* table) {
    return std::stoi(rawQuery(path, std::string("SELECT COUNT(*) FROM ") + table + ";"));
}

// Makes inserting the document chunk with id `id` fail inside SQLite.
static void failDocumentInsertAt(const std::string& path, int id) {
    rawExec(path, "CREATE TRIGGER fail_doc BEFORE INSERT ON documents WHEN NEW.id = " +
                  std::to_string(id) + " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;");
}

TEST(storage_uses_wal_journal) {
    TempDb t;
    CHECK_EQ(rawQuery(t.path, "PRAGMA journal_mode;"), std::string("wal"));
}

TEST(storage_save_never_overwrites_an_existing_id) {
    TempDb t;
    CHECK(t.storage.saveVector({1, "original", "c", {1, 2}}));
    CHECK(!t.storage.saveVector({1, "intruder", "c", {3, 4}}));   // used to silently REPLACE
    CHECK_EQ(t.storage.loadVectors()[0].metadata, std::string("original"));
    CHECK(t.storage.saveDocument({1, "original", "x", {1}}));
    CHECK(!t.storage.saveDocument({1, "intruder", "y", {2}}));
    CHECK_EQ(t.storage.loadDocuments()[0].title, std::string("original"));
}

TEST(storage_max_ids_count_every_row) {
    TempDb t;
    CHECK_EQ(t.storage.maxVectorId(), 0);
    CHECK_EQ(t.storage.maxDocumentId(), 0);
    rawExec(t.path, "INSERT INTO vectors VALUES (9, 'bad', 'c', 'not,numbers');"
                    "INSERT INTO documents(id, filename, chunk_text, embedding) VALUES (4, 'd', 't', '1,2');");
    CHECK_EQ(t.storage.maxVectorId(), 9);
    CHECK_EQ(t.storage.maxDocumentId(), 4);
}

TEST(transaction_commit_persists) {
    TempDb t;
    {
        StorageManager::Transaction tx(t.storage);
        CHECK(tx.active());
        CHECK(t.storage.saveVector({1, "a", "c", {1}}));
        CHECK(t.storage.saveVector({2, "b", "c", {2}}));
        CHECK(tx.commit());
        CHECK(!tx.active());
        CHECK(!tx.commit());   // only once
    }
    t.reopen();
    CHECK_EQ(t.storage.loadVectors().size(), 2u);
}

TEST(transaction_without_commit_rolls_back) {
    TempDb t;
    {
        StorageManager::Transaction tx(t.storage);
        CHECK(t.storage.saveVector({1, "a", "c", {1}}));
    }   // destroyed without commit()
    CHECK(t.storage.loadVectors().empty());
    {
        StorageManager::Transaction tx(t.storage);
        CHECK(t.storage.saveVector({1, "a", "c", {1}}));
        tx.rollback();
        CHECK(!tx.commit());
    }
    CHECK(t.storage.loadVectors().empty());
    CHECK(t.storage.saveVector({1, "a", "c", {1}}));   // connection usable afterwards
}

TEST(transaction_on_unopened_storage_is_inactive) {
    StorageManager s;
    StorageManager::Transaction tx(s);
    CHECK(!tx.active());
    CHECK(!tx.commit());
}

TEST(vectordb_new_ids_skip_rows_that_failed_to_load) {
    TempDb t;
    rawExec(t.path, "INSERT INTO vectors VALUES (5, 'corrupt', 'c', 'x,y');");
    VectorDB db(16, &t.storage);
    db.loadFromStorage();
    CHECK_EQ(db.size(), 0u);
    CHECK_EQ(db.insert("new", "c", emb16(0.1f), cosine), 6);   // not 1, and does not replace row 5
    CHECK_EQ(rawQuery(t.path, "SELECT metadata FROM vectors WHERE id = 5;"), std::string("corrupt"));
}

TEST(documentdb_new_ids_skip_rows_that_failed_to_load) {
    TempDb t;
    rawExec(t.path, "INSERT INTO documents(id, filename, chunk_text, embedding) VALUES (1, 'A', 'a', '1,0,0'),"
                    " (7, 'other model', 'b', '1,0,0,0,0');");   // skipped: wrong size
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    CHECK_EQ(d.size(), 1u);
    CHECK_EQ(d.insert("C", "c", {0, 1, 0}), 8);
    CHECK_EQ(rawCount(t.path, "documents"), 3);
}

TEST(documentdb_insertBatch_is_all_or_nothing) {
    TempDb t;
    DocumentDB d(&t.storage);
    failDocumentInsertAt(t.path, 2);   // second of three chunks fails
    std::vector<int> ids;
    std::vector<DocumentDB::NewChunk> chunks{{"c1", "one", {1, 0}}, {"c2", "two", {0, 1}}, {"c3", "three", {1, 1}}};
    CHECK(!d.insertBatch(chunks, ids));
    CHECK(ids.empty());
    CHECK_EQ(d.size(), 0u);                        // nothing in memory
    CHECK_EQ(rawCount(t.path, "documents"), 0);    // chunk 1 was rolled back
    CHECK(d.search({1, 0}, 5).empty());

    rawExec(t.path, "DROP TRIGGER fail_doc;");
    CHECK(d.insertBatch(chunks, ids));
    CHECK((ids == std::vector<int>{1, 2, 3}));     // no ids burned by the failure
    t.reopen();
    DocumentDB restored(&t.storage);
    restored.loadFromStorage();
    CHECK_EQ(restored.size(), 3u);
}

TEST(documentdb_insertBatch_rejects_mixed_sizes_and_empty) {
    TempDb t;
    DocumentDB d(&t.storage);
    std::vector<int> ids;
    CHECK(!d.insertBatch({}, ids));
    CHECK(!d.insertBatch({{"a", "a", {1, 0}}, {"b", "b", {1, 0, 0}}}, ids));
    CHECK_EQ(rawCount(t.path, "documents"), 0);
    CHECK_EQ(d.size(), 0u);
}

TEST(concurrent_rollbacks_never_take_other_writes_with_them) {
    // DocumentDB and VectorDB share one SQLite connection. Without the shared
    // storage lock, a vector saved while a document transaction is open joins
    // that transaction and is rolled back with it, while staying in memory.
    TempDb t;
    VectorDB vdb(16, &t.storage);
    DocumentDB ddb(&t.storage);
    rawExec(t.path, "CREATE TRIGGER fail_doc BEFORE INSERT ON documents WHEN NEW.text = 'fail'"
                    " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;");
    const int N = 300;
    std::thread docs([&] {
        std::vector<int> ids;
        for (int i = 0; i < N; i++)   // first chunk is written, second fails -> rollback
            ddb.insertBatch({{"ok", "ok", {1, 0}}, {"bad", "fail", {0, 1}}}, ids);
    });
    std::thread vecs([&] {
        for (int i = 0; i < N; i++)
            vdb.insert("v" + std::to_string(i), "c", emb16(0.001f * i), cosine);
    });
    docs.join();
    vecs.join();
    CHECK_EQ(vdb.size(), (size_t)N);
    CHECK_EQ(rawCount(t.path, "vectors"), N);      // every vector in memory is also on disk
    CHECK_EQ(rawCount(t.path, "documents"), 0);
    CHECK_EQ(ddb.size(), 0u);
}

// ── Document metadata, bulk operations, health (Task 6) ─────────────

// A database file as Sprint 3 created it: the 4-column documents table.
static void createSprint3Db(const std::string& path) {
    rawExec(path,
        "CREATE TABLE vectors(id INTEGER PRIMARY KEY, metadata TEXT, category TEXT, embedding TEXT);"
        "CREATE TABLE documents(id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL,"
        " chunk_text TEXT NOT NULL, embedding TEXT NOT NULL);"
        "INSERT INTO documents VALUES (1, 'Net [1/2]', 'tcp', '1,0'), (2, 'Net [2/2]', 'udp', '0,1'),"
        " (3, 'Solo', 'one', '1,1'), (4, 'Odd [x/2]', 'two', '1,1'), (5, 'Late [3/2]', 'bad', '1,1');");
}

TEST(storage_migrates_sprint3_documents_table) {
    std::string path = vt::tempDbPath("migrate");
    createSprint3Db(path);
    {
        StorageManager s;
        CHECK(s.open(path));
        CHECK(s.initializeSchema());
        CHECK(s.initializeSchema());   // second run: nothing left to add
        auto docs = s.loadDocuments();
        CHECK_EQ(docs.size(), 5u);
        // "Net [1/2]" + "Net [2/2]" are one document, identified by its first chunk
        CHECK_EQ(docs[0].docId, 1);
        CHECK_EQ(docs[1].docId, 1);
        CHECK_EQ(docs[1].docTitle, std::string("Net"));
        CHECK_EQ(docs[1].chunkIndex, 2);
        CHECK_EQ(docs[1].chunkCount, 2);
        CHECK_EQ(docs[1].sourceType, std::string("text"));
        CHECK_EQ(docs[1].createdAt, std::string(""));
        CHECK_EQ(docs[2].docId, 3);
        CHECK_EQ(docs[2].docTitle, std::string("Solo"));
        // suffixes that are not a valid [i/n] are left alone
        CHECK_EQ(docs[3].docTitle, std::string("Odd [x/2]"));
        CHECK_EQ(docs[3].docId, 4);
        CHECK_EQ(docs[4].docTitle, std::string("Late [3/2]"));

        // New rows carry metadata next to legacy ones.
        CHECK(s.saveDocument({6, "New", "x", {1, 0}, 0, "New", 1, 1, "md", "a.md", "2026-12-17T00:00:00.000Z"}));
    }
    StorageManager s;
    CHECK(s.open(path));
    CHECK(s.initializeSchema());
    auto docs = s.loadDocuments();
    CHECK_EQ(docs.size(), 6u);
    CHECK_EQ(docs[5].docId, 6);   // docId 0 when saving means "use the id"
    CHECK_EQ(docs[5].sourceType, std::string("md"));
    CHECK_EQ(docs[5].originalFile, std::string("a.md"));
    s.close();
    vt::removeFile(path);
}

TEST(new_database_needs_no_migration) {
    std::string out;
    {
        std::ostringstream buf;
        logger::setSink(&buf);
        { TempDb t; t.reopen(); }
        logger::setSink(nullptr);
        out = buf.str();
    }
    CHECK(out.find("migrated") == std::string::npos);
}

TEST(documentdb_metadata_survives_restart) {
    TempDb t;
    {
        DocumentDB d(&t.storage);
        std::vector<int> ids;
        DocumentDB::DocMeta meta{"Guide", "md", "guide.md"};
        CHECK(d.insertBatch({{"Guide [1/2]", "a", {1, 0}}, {"Guide [2/2]", "b", {0, 1}}}, ids, meta));
        CHECK(d.insertBatch({{"Plain", "c", {1, 1}}}, ids));
    }
    t.reopen();
    DocumentDB d(&t.storage);
    d.loadFromStorage();
    auto all = d.all();
    CHECK_EQ(all.size(), 3u);
    CHECK_EQ(all[1].id, 2);
    CHECK_EQ(all[1].docId, 1);
    CHECK_EQ(all[1].docTitle, std::string("Guide"));
    CHECK_EQ(all[1].chunkIndex, 2);
    CHECK_EQ(all[1].chunkCount, 2);
    CHECK_EQ(all[1].sourceType, std::string("md"));
    CHECK_EQ(all[1].originalFile, std::string("guide.md"));
    CHECK(std::regex_match(all[1].createdAt, std::regex(R"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z)")));
    CHECK_EQ(all[0].createdAt, all[1].createdAt);   // one timestamp per document
    CHECK_EQ(all[2].docId, 3);
    CHECK_EQ(all[2].docTitle, std::string("Plain"));   // defaults: first chunk title, "text"
    CHECK_EQ(all[2].sourceType, std::string("text"));

    auto docs = d.documents();
    CHECK_EQ(docs.size(), 2u);
    CHECK_EQ(docs[0].docId, 1);
    CHECK((docs[0].chunkIds == std::vector<int>{1, 2}));
    CHECK_EQ(d.documentCount(), 2u);
}

TEST(listings_are_ordered_by_id) {
    TempDb t;
    VectorDB v(16, &t.storage);
    DocumentDB d(&t.storage);
    for (int i = 0; i < 40; i++) {
        v.insert("v", "c", emb16(0.01f * i), cosine);
        d.insert("d", "t", {1.0f, (float)i});
    }
    int prev = 0;
    for (auto& x : v.all()) { CHECK(x.id > prev); prev = x.id; }
    prev = 0;
    for (auto& x : d.all()) { CHECK(x.id > prev); prev = x.id; }
}

TEST(documentdb_removeBatch_chunks_and_documents) {
    TempDb t;
    DocumentDB d(&t.storage);
    std::vector<int> ids;
    CHECK(d.insertBatch({{"A1", "a", {1, 0}}, {"A2", "b", {0, 1}}}, ids));   // doc 1: chunks 1,2
    CHECK(d.insertBatch({{"B", "c", {1, 1}}}, ids));                        // doc 3: chunk 3
    CHECK(d.insertBatch({{"C", "d", {1, 2}}}, ids));                        // doc 4: chunk 4

    auto r = d.removeBatch({4}, {1});
    CHECK(r.ok());
    CHECK((r.removed == std::vector<int>{1, 2, 4}));
    CHECK_EQ(d.size(), 1u);
    CHECK_EQ(rawCount(t.path, "documents"), 1);
    CHECK_EQ(d.search({1, 1}, 5).size(), 1u);
}

TEST(documentdb_removeBatch_is_all_or_nothing) {
    TempDb t;
    DocumentDB d(&t.storage);
    std::vector<int> ids;
    CHECK(d.insertBatch({{"A1", "a", {1, 0}}, {"A2", "b", {0, 1}}}, ids));
    CHECK(d.insertBatch({{"B", "c", {1, 1}}}, ids));

    auto r = d.removeBatch({1, 9, 9}, {7});   // 9 and doc 7 do not exist
    CHECK(!r.ok());
    CHECK((r.missingIds == std::vector<int>{9}));
    CHECK((r.missingDocIds == std::vector<int>{7}));
    CHECK(r.removed.empty());
    CHECK_EQ(d.size(), 3u);
    CHECK_EQ(rawCount(t.path, "documents"), 3);

    // SQLite fails on the second delete: the first is rolled back too.
    rawExec(t.path, "CREATE TRIGGER no_del BEFORE DELETE ON documents WHEN OLD.id = 3"
                    " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;");
    r = d.removeBatch({1, 3}, {});
    CHECK(r.storageFailed);
    CHECK(r.removed.empty());
    CHECK_EQ(d.size(), 3u);
    CHECK_EQ(rawCount(t.path, "documents"), 3);
    CHECK_EQ(d.search({1, 0}, 1).size(), 1u);
}

TEST(vectordb_insertBatch_is_atomic) {
    TempDb t;
    VectorDB v(16, &t.storage);
    std::vector<int> ids;
    CHECK(v.insertBatch({{"a", "c", emb16(0.1f)}, {"b", "c", emb16(0.2f)}}, ids, cosine));
    CHECK((ids == std::vector<int>{1, 2}));

    // a wrong-sized item rejects the whole batch
    CHECK(!v.insertBatch({{"ok", "c", emb16(0.3f)}, {"short", "c", {1, 2}}}, ids, cosine));
    CHECK(!v.insertBatch({}, ids, cosine));
    CHECK(ids.empty());

    // SQLite fails on the 2nd row: the 1st is rolled back, no ids are burned
    rawExec(t.path, "CREATE TRIGGER fail_vec BEFORE INSERT ON vectors WHEN NEW.id = 4"
                    " BEGIN SELECT RAISE(ABORT, 'injected failure'); END;");
    CHECK(!v.insertBatch({{"c", "c", emb16(0.3f)}, {"d", "c", emb16(0.4f)}}, ids, cosine));
    CHECK_EQ(v.size(), 2u);
    CHECK_EQ(rawCount(t.path, "vectors"), 2);
    rawExec(t.path, "DROP TRIGGER fail_vec;");
    CHECK(v.insertBatch({{"c", "c", emb16(0.3f)}, {"d", "c", emb16(0.4f)}}, ids, cosine));
    CHECK((ids == std::vector<int>{3, 4}));

    t.reopen();
    VectorDB restored(16, &t.storage);
    restored.loadFromStorage();
    CHECK_EQ(restored.size(), 4u);
    CHECK_EQ(restored.search(emb16(0.4f), 1, "euclidean", "bruteforce").hits[0].id, 4);
}

TEST(storage_health) {
    TempDb t;
    t.storage.saveVector({1, "a", "c", {1}});
    auto h = t.storage.health();
    CHECK(h.ok);
    CHECK_EQ(h.journalMode, std::string("wal"));
    CHECK_EQ(h.vectorRows, 1LL);
    CHECK_EQ(h.documentRows, 0LL);

    rawExec(t.path, "DROP TABLE documents;");
    h = t.storage.health();
    CHECK(!h.ok);
    CHECK(h.error.find("documents") != std::string::npos);

    StorageManager closed;
    CHECK(!closed.health().ok);
    CHECK_EQ(closed.health().error, std::string("database is not open"));
}
