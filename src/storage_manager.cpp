#include "storage_manager.h"

#include <sstream>
#include <vector>
#include <string>
#include "logger.h"
#include <iomanip>

// sqlite3_column_text returns NULL for SQL NULL; building a std::string from
// NULL is undefined behaviour, so map it to "".
static std::string columnText(sqlite3_stmt* stmt, int col)
{
    const unsigned char* t = sqlite3_column_text(stmt, col);
    return t ? reinterpret_cast<const char*>(t) : "";
}

// SQLite's message for the last failure on this connection.
static std::string sqliteError(sqlite3* db)
{
    return db ? sqlite3_errmsg(db) : "database is not open";
}

// Rows saved before the metadata columns existed: derive the document from
// the "<title> [i/n]" chunk naming /doc/insert has always used. Chunks of one
// document were inserted with consecutive ids, so its first chunk is id-(i-1).
static void inferLegacyMetadata(StoredDocument& d)
{
    d.docId = d.id;
    d.docTitle = d.title;
    d.chunkIndex = d.chunkCount = 1;
    d.sourceType = "text";

    const std::string& t = d.title;
    size_t open = t.rfind(" [");
    if (open == std::string::npos || t.empty() || t.back() != ']')
        return;
    std::string inside = t.substr(open + 2, t.size() - open - 3);   // "i/n"
    size_t slash = inside.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 == inside.size() ||
        inside.find_first_not_of("0123456789/") != std::string::npos || inside.size() > 12)
        return;
    int i = std::stoi(inside.substr(0, slash));
    int n = std::stoi(inside.substr(slash + 1));
    if (i < 1 || n < 2 || i > n || d.id - (i - 1) < 1)
        return;
    d.docId = d.id - (i - 1);
    d.docTitle = t.substr(0, open);
    d.chunkIndex = i;
    d.chunkCount = n;
}

StorageManager::StorageManager() : db(nullptr) {}

StorageManager::~StorageManager() {
    close();
}

bool StorageManager::open(const std::string& dbPath) {
    std::lock_guard<std::recursive_mutex> lk(mu);
    close();   // reopening: release the previous connection
    if (sqlite3_open(dbPath.c_str(), &db) != SQLITE_OK) {
        LOG_ERROR("Storage", "failed to open database " << dbPath << ": " << sqliteError(db));

        sqlite3_close(db);
        db = nullptr;
        return false;
    }

    // Write-ahead log: crash-safe commits, and readers (e.g. a DB browser)
    // do not block the server. Not fatal if unsupported (e.g. network drives).
    std::string mode;
    sqlite3_exec(db, "PRAGMA journal_mode=WAL;",
                 [](void* out, int, char** vals, char**) {
                     *static_cast<std::string*>(out) = vals[0] ? vals[0] : "";
                     return 0;
                 },
                 &mode, nullptr);
    if (mode != "wal")
        LOG_WARN("Storage", "WAL journal mode unavailable, using '" << mode << "'");

    // Wait up to 5 s instead of failing at once if another process holds a lock.
    sqlite3_busy_timeout(db, 5000);

    LOG_INFO("Storage", "database opened: " << dbPath << " (journal: " << mode << ")");
    return true;
}

void StorageManager::close() {
    std::lock_guard<std::recursive_mutex> lk(mu);
    if (db != nullptr) {
        sqlite3_close(db);
        db = nullptr;

        LOG_INFO("Storage", "database closed");
    }
}

std::string StorageManager::serializeEmbedding(
    const std::vector<float>& embedding)
{
    std::ostringstream oss;
    oss << std::setprecision(9);   // 9 significant digits round-trips a float exactly

    for (size_t i = 0; i < embedding.size(); i++) {
        oss << embedding[i];

        if (i != embedding.size() - 1)
            oss << ",";
    }

    return oss.str();
}

std::vector<float> StorageManager::deserializeEmbedding(
    const std::string& embeddingStr)
{
    std::vector<float> embedding;

    std::stringstream ss(embeddingStr);
    std::string value;

    while (std::getline(ss, value, ',')) {
        embedding.push_back(std::stof(value));
    }

    return embedding;
}

bool StorageManager::saveVector(const VectorItem& item)
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    const char* sql =
        "INSERT INTO vectors(id, metadata, category, embedding) VALUES(?, ?, ?, ?);";

    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to prepare INSERT statement: " << sqliteError(db));
        return false;
    }

    sqlite3_bind_int(stmt, 1, item.id);

    sqlite3_bind_text(
        stmt,
        2,
        item.metadata.c_str(),
        -1,
        SQLITE_TRANSIENT
    );

    sqlite3_bind_text(
        stmt,
        3,
        item.category.c_str(),
        -1,
        SQLITE_TRANSIENT
    );

    std::string embedding = serializeEmbedding(item.emb);

    sqlite3_bind_text(
        stmt,
        4,
        embedding.c_str(),
        -1,
        SQLITE_TRANSIENT
    );

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        LOG_ERROR("Storage", "failed to insert vector: " << sqliteError(db));
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);

    return true;
}


std::vector<VectorItem> StorageManager::loadVectors()
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    std::vector<VectorItem> vectors;

    const char* sql =
        "SELECT id, metadata, category, embedding FROM vectors;";

    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to prepare SELECT statement: " << sqliteError(db));
        return vectors;
    }

    while (sqlite3_step(stmt) == SQLITE_ROW)
    {
        VectorItem item;

        item.id       = sqlite3_column_int(stmt, 0);
        item.metadata = columnText(stmt, 1);
        item.category = columnText(stmt, 2);

        try
        {
            item.emb = deserializeEmbedding(columnText(stmt, 3));
        }
        catch (const std::exception&)
        {
            item.emb.clear();
        }

        if (item.emb.empty())
        {
            LOG_WARN("Storage", "skipping vector " << item.id << ": missing or malformed embedding");
            continue;
        }

        vectors.push_back(item);
    }

    sqlite3_finalize(stmt);

    return vectors;
}


bool StorageManager::initializeSchema() {
    std::lock_guard<std::recursive_mutex> lk(mu);
    if (!db) {
        LOG_ERROR("Storage", "initializeSchema called before open()");
        return false;
    }

    const char* createVectorsTable = R"(
        CREATE TABLE IF NOT EXISTS vectors(
            id INTEGER PRIMARY KEY,
            metadata TEXT,
            category TEXT,
            embedding TEXT
        );
    )";

    const char* createDocumentsTable = R"(
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            doc_id INTEGER,
            doc_title TEXT,
            chunk_index INTEGER,
            chunk_count INTEGER,
            source_type TEXT,
            original_file TEXT,
            created_at TEXT
        );
    )";

    char* errMsg = nullptr;

    if (sqlite3_exec(db, createVectorsTable, nullptr, nullptr, &errMsg) != SQLITE_OK) {
        LOG_ERROR("Storage", "creating vectors table failed: " << errMsg);
        sqlite3_free(errMsg);
        return false;
    }

    if (sqlite3_exec(db, createDocumentsTable, nullptr, nullptr, &errMsg) != SQLITE_OK) {
        LOG_ERROR("Storage", "creating documents table failed: " << errMsg);
        sqlite3_free(errMsg);
        return false;
    }

    // Metadata columns added in Sprint 4. Databases created earlier lack
    // them; ALTER TABLE adds them (existing rows get NULL).
    static const char* const metadataColumns[][2] = {
        {"doc_id", "INTEGER"},      {"doc_title", "TEXT"},
        {"chunk_index", "INTEGER"}, {"chunk_count", "INTEGER"},
        {"source_type", "TEXT"},    {"original_file", "TEXT"},
        {"created_at", "TEXT"},
    };

    std::vector<std::string> existing;
    sqlite3_stmt* info = nullptr;
    if (sqlite3_prepare_v2(db, "PRAGMA table_info(documents);", -1, &info, nullptr) != SQLITE_OK) {
        LOG_ERROR("Storage", "reading documents columns failed: " << sqliteError(db));
        return false;
    }
    while (sqlite3_step(info) == SQLITE_ROW)
        existing.push_back(columnText(info, 1));
    sqlite3_finalize(info);

    for (const auto& col : metadataColumns) {
        bool present = false;
        for (const auto& e : existing)
            present = present || e == col[0];
        if (present)
            continue;
        std::string sql = std::string("ALTER TABLE documents ADD COLUMN ") + col[0] + " " + col[1] + ";";
        if (!exec(sql.c_str()))
            return false;
        LOG_INFO("Storage", "migrated documents table: added column " << col[0]);
    }

    LOG_DEBUG("Storage", "schema initialized");
    return true;
}

bool StorageManager::deleteVector(int id)
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    const char* sql =
        "DELETE FROM vectors WHERE id = ?;";

    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to prepare DELETE statement: " << sqliteError(db));
        return false;
    }

    sqlite3_bind_int(stmt, 1, id);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        LOG_ERROR("Storage", "failed to delete vector: " << sqliteError(db));
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);

    return true;
}


bool StorageManager::saveDocument(const StoredDocument& document)
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    const char* sql =
        "INSERT INTO documents "
        "(id, filename, chunk_text, embedding, doc_id, doc_title, chunk_index, "
        "chunk_count, source_type, original_file, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);";

    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to prepare document INSERT statement: " << sqliteError(db));
        return false;
    }

    sqlite3_bind_int(stmt, 1, document.id);

    sqlite3_bind_text(
        stmt,
        2,
        document.title.c_str(),
        -1,
        SQLITE_TRANSIENT
    );

    sqlite3_bind_text(
        stmt,
        3,
        document.text.c_str(),
        -1,
        SQLITE_TRANSIENT
    );

    std::string embedding = serializeEmbedding(document.emb);

    sqlite3_bind_text(
        stmt,
        4,
        embedding.c_str(),
        -1,
        SQLITE_TRANSIENT
    );

    sqlite3_bind_int(stmt, 5, document.docId ? document.docId : document.id);
    sqlite3_bind_text(stmt, 6, document.docTitle.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 7, document.chunkIndex);
    sqlite3_bind_int(stmt, 8, document.chunkCount);
    sqlite3_bind_text(stmt, 9, document.sourceType.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 10, document.originalFile.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 11, document.createdAt.c_str(), -1, SQLITE_TRANSIENT);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        LOG_ERROR("Storage", "failed to insert document: " << sqliteError(db));
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);

    return true;
}


std::vector<StoredDocument> StorageManager::loadDocuments()
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    std::vector<StoredDocument> documents;

    const char* sql =
        "SELECT id, filename, chunk_text, embedding, doc_id, doc_title, chunk_index, "
        "chunk_count, source_type, original_file, created_at "
        "FROM documents ORDER BY id;";

    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to prepare document SELECT statement: " << sqliteError(db));
        return documents;
    }

    while (sqlite3_step(stmt) == SQLITE_ROW)
    {
        StoredDocument document;

        document.id    = sqlite3_column_int(stmt, 0);
        document.title = columnText(stmt, 1);
        document.text  = columnText(stmt, 2);

        try
        {
            document.emb = deserializeEmbedding(columnText(stmt, 3));
        }
        catch (const std::exception&)
        {
            document.emb.clear();
        }

        if (document.emb.empty())
        {
            LOG_WARN("Storage", "skipping document " << document.id << ": missing or malformed embedding");
            continue;
        }

        if (sqlite3_column_type(stmt, 4) != SQLITE_NULL)
        {
            document.docId        = sqlite3_column_int(stmt, 4);
            document.docTitle     = columnText(stmt, 5);
            document.chunkIndex   = sqlite3_column_int(stmt, 6);
            document.chunkCount   = sqlite3_column_int(stmt, 7);
            document.sourceType   = columnText(stmt, 8);
            document.originalFile = columnText(stmt, 9);
            document.createdAt    = columnText(stmt, 10);
        }
        else
        {
            inferLegacyMetadata(document);
        }

        documents.push_back(document);
    }

    sqlite3_finalize(stmt);

    return documents;
}


bool StorageManager::deleteDocument(int id)
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    const char* sql =
        "DELETE FROM documents WHERE id = ?;";

    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to prepare document DELETE statement: " << sqliteError(db));
        return false;
    }

    sqlite3_bind_int(stmt, 1, id);

    if (sqlite3_step(stmt) != SQLITE_DONE)
    {
        LOG_ERROR("Storage", "failed to delete document: " << sqliteError(db));
        sqlite3_finalize(stmt);
        return false;
    }

    sqlite3_finalize(stmt);

    return true;
}


bool StorageManager::exec(const char* sql)
{
    std::lock_guard<std::recursive_mutex> lk(mu);

    if (!db)
        return false;

    char* errMsg = nullptr;
    if (sqlite3_exec(db, sql, nullptr, nullptr, &errMsg) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "'" << sql << "' failed: " << (errMsg ? errMsg : sqliteError(db)));
        sqlite3_free(errMsg);
        return false;
    }
    return true;
}


int StorageManager::maxId(const char* table)
{
    std::lock_guard<std::recursive_mutex> lk(mu);

    std::string sql = std::string("SELECT COALESCE(MAX(id), 0) FROM ") + table + ";";
    sqlite3_stmt* stmt;

    if (!db || sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    {
        LOG_ERROR("Storage", "failed to read max id of " << table << ": " << sqliteError(db));
        return 0;
    }

    int id = sqlite3_step(stmt) == SQLITE_ROW ? sqlite3_column_int(stmt, 0) : 0;
    sqlite3_finalize(stmt);
    return id;
}

int StorageManager::maxVectorId() { return maxId("vectors"); }

int StorageManager::maxDocumentId() { return maxId("documents"); }


// ── Transaction ─────────────────────────────────────────────────────

StorageManager::Transaction::Transaction(StorageManager& s)
    : sm(s), lock(s.mu)
{
    // IMMEDIATE takes the write lock now, so COMMIT cannot fail with BUSY later.
    if (sm.exec("BEGIN IMMEDIATE;"))
        state = State::Open;
}

StorageManager::Transaction::~Transaction()
{
    if (state == State::Open)
        rollback();
}

bool StorageManager::Transaction::commit()
{
    if (state != State::Open)
        return false;
    if (!sm.exec("COMMIT;"))
    {
        rollback();
        return false;
    }
    state = State::Done;
    return true;
}

void StorageManager::Transaction::rollback()
{
    if (state != State::Open)
        return;
    // ROLLBACK can only fail if SQLite already rolled back (e.g. after an
    // I/O error); either way the transaction is over.
    if (sqlite3_get_autocommit(sm.db) == 0)
        sm.exec("ROLLBACK;");
    state = State::Done;
}


StorageHealth StorageManager::health()
{
    std::lock_guard<std::recursive_mutex> lk(mu);
    StorageHealth h;
    if (!db) {
        h.error = "database is not open";
        return h;
    }

    auto scalar = [&](const char* sql, std::string& out) {
        sqlite3_stmt* st = nullptr;
        if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) != SQLITE_OK)
            return false;
        bool ok = sqlite3_step(st) == SQLITE_ROW;
        if (ok)
            out = columnText(st, 0);
        sqlite3_finalize(st);
        return ok;
    };

    std::string vectors, documents;
    if (!scalar("PRAGMA journal_mode;", h.journalMode) ||
        !scalar("SELECT COUNT(*) FROM vectors;", vectors) ||
        !scalar("SELECT COUNT(*) FROM documents;", documents)) {
        h.error = sqliteError(db);
        return h;
    }
    h.vectorRows = std::stoll(vectors);
    h.documentRows = std::stoll(documents);
    h.ok = true;
    return h;
}
