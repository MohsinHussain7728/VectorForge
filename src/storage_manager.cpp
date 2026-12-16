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

StorageManager::StorageManager() : db(nullptr) {}

StorageManager::~StorageManager() {
    close();
}

bool StorageManager::open(const std::string& dbPath) {
    if (sqlite3_open(dbPath.c_str(), &db) != SQLITE_OK) {
        LOG_ERROR("Storage", "failed to open database " << dbPath << ": " << sqliteError(db));

        sqlite3_close(db);
        db = nullptr;
        return false;
    }

    LOG_INFO("Storage", "database opened: " << dbPath);
    return true;
}

void StorageManager::close() {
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
    const char* sql =
        "INSERT OR REPLACE INTO vectors(id, metadata, category, embedding) VALUES(?, ?, ?, ?);";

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
            embedding TEXT NOT NULL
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

    LOG_DEBUG("Storage", "schema initialized");
    return true;
}

bool StorageManager::deleteVector(int id)
{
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
    const char* sql =
        "INSERT OR REPLACE INTO documents "
        "(id, filename, chunk_text, embedding) "
        "VALUES (?, ?, ?, ?);";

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
    std::vector<StoredDocument> documents;

    const char* sql =
        "SELECT id, filename, chunk_text, embedding "
        "FROM documents;";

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

        documents.push_back(document);
    }

    sqlite3_finalize(stmt);

    return documents;
}


bool StorageManager::deleteDocument(int id)
{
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