// Tests: StorageManager, VectorDB and DocumentDB persistence, restore and
// consistency when SQLite fails. Each test uses its own throwaway DB file.

#include "test_framework.h"

#include "document_db.h"
#include "storage_manager.h"
#include "vector_db.h"

#include <sqlite3.h>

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
