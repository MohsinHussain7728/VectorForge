# VectorForge — Build a Vector Database from Scratch in C++

A fully working **modular Vector Database** built from scratch in C++ with a web UI, REST API, SQLite persistence, document ingestion, and a RAG pipeline powered by Ollama.

Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side-by-side, allowing their performance to be compared using different distance metrics.

> Built as an educational project to understand how modern vector databases work internally — from indexing and similarity search to persistence, embeddings, and Retrieval-Augmented Generation.

---

## What This Project Does

| Feature | Description |
|---|---|
| **3 Search Algorithms** | HNSW, KD-Tree, and Brute Force — run all three and compare speed |
| **3 Distance Metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **16D Demo Vectors** | Semantic demo vectors across CS, Math, Food, and Sports |
| **2D PCA Scatter Plot** | Live visualization of semantic space |
| **Real Document Embedding** | Ollama embeds text using `nomic-embed-text` (768D) |
| **Document Chunking** | Long documents are automatically split into overlapping chunks |
| **Document Semantic Search** | Search documents using vector similarity |
| **RAG Pipeline** | Retrieve relevant document chunks and generate answers using `llama3.2` |
| **SQLite Persistence** | Vector data is persisted locally using SQLite |
| **Startup Restoration** | Persisted vectors are loaded and indexes are rebuilt on startup |
| **Persistent Deletion** | Deleted vectors are removed from memory and SQLite |
| **Full REST API** | Vector CRUD, search, benchmark, HNSW info, documents, RAG, and status |
| **Web UI** | Search, benchmarking, document ingestion, visualization, and AI question answering |

---

## Architecture

### Overall Architecture

```text
                         ┌──────────────────┐
                         │      Web UI      │
                         └────────┬─────────┘
                                  │
                                  ▼
                         ┌──────────────────┐
                         │     REST API     │
                         └────────┬─────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 │                                 │
                 ▼                                 ▼
          ┌─────────────┐                    ┌─────────────┐
          │  VectorDB   │                    │ DocumentDB  │
          └──────┬──────┘                    └──────┬──────┘
                 │                                  │
        ┌────────┼────────┐                   ┌─────┴─────┐
        ▼        ▼        ▼                   ▼           ▼
   BruteForce KD-Tree   HNSW             BruteForce     HNSW
        │        │        │                   │           │
        └────────┴────────┘                   │           │
                 │                            │           │
                 └──────────────┬─────────────┘
                                ▼
                       ┌─────────────────┐
                       │ StorageManager  │
                       └────────┬────────┘
                                │
                                ▼
                             SQLite
                                │
                                ▼
                     data/vectorforge.db
```

### Vector Search Pipeline

```text
Client / Web UI
      │
      ▼
   REST API
      │
      ▼
   VectorDB
      │
      ├──────────────┬──────────────┐
      ▼              ▼              ▼
 Brute Force      KD-Tree         HNSW
      │              │              │
      └──────────────┴──────────────┘
                     │
                     ▼
              Search Results
```

### Persistent Vector Storage

```text
VectorDB
   │
   ▼
StorageManager
   │
   ▼
SQLite
   │
   └── data/vectorforge.db

Application Restart
   │
   ▼
SQLite
   │
   ▼
Load persisted vectors
   │
   ▼
VectorDB
   │
   ├── Brute Force rebuilt
   ├── KD-Tree rebuilt
   └── HNSW rebuilt
```

### Document + RAG Pipeline

```text
Document
   │
   ▼
Chunking
   │
   ▼
Ollama
nomic-embed-text
   │
   ▼
768D Embedding
   │
   ▼
DocumentDB
   │
   ├── Brute Force
   └── HNSW
   │
   ▼
Semantic Retrieval
   │
   ▼
Retrieved Context
   │
   ▼
Ollama
llama3.2
   │
   ▼
Generated Answer
```

---

## How It Works

### Vector Database

VectorForge stores vectors together with metadata and category information.

For every vector, the system maintains:

```text
VectorDB
 │
 ├── In-memory store
 │
 ├── Brute Force index
 │
 ├── KD-Tree index
 │
 └── HNSW index
```

When a vector is inserted:

```text
Vector
  │
  ├── Store in memory
  │
  ├── Insert into Brute Force
  │
  ├── Insert into KD-Tree
  │
  ├── Insert into HNSW
  │
  └── Save to SQLite
```

When the application restarts:

```text
SQLite
   │
   ▼
StorageManager
   │
   ▼
VectorDB
   │
   ├── Restore vectors
   ├── Rebuild Brute Force
   ├── Rebuild KD-Tree
   └── Rebuild HNSW
```

This allows vector data to survive server restarts.

---

## HNSW

**HNSW (Hierarchical Navigable Small World)** is an approximate nearest-neighbor search algorithm based on a multilayer graph.

Nodes are organized into multiple layers:

```text
Layer 2:       A -------- D
                \        /

Layer 1:     A ---- B ---- D ---- F
                \    |    /

Layer 0:   A -- B -- C -- D -- E -- F
```

Search starts from the upper layers and progressively moves toward the closest region.

The current implementation uses:

```text
M = 16
efConstruction = 200
efSearch = 50
```

HNSW is particularly useful for high-dimensional embeddings such as the 768-dimensional document embeddings used in this project.

---

## KD-Tree

KD-Tree is a binary space-partitioning data structure.

Each node splits the vector space using one dimension.

```text
             Root
              │
       ┌──────┴──────┐
       │             │
    Left Region   Right Region
       │             │
    ┌──┴──┐       ┌──┴──┐
    ...   ...     ...   ...
```

KD-Trees can work well for lower-dimensional data.

However, their effectiveness decreases as dimensionality increases because of the **curse of dimensionality**.

This project uses:

```text
Demo vectors       → 16D
Document embeddings → 768D
```

This provides a practical comparison between KD-Tree and HNSW across different dimensionalities.

---

## Brute Force Search

Brute Force compares the query vector against every stored vector.

```text
Query
 │
 ├── Compare with Vector 1
 ├── Compare with Vector 2
 ├── Compare with Vector 3
 ├── ...
 └── Compare with Vector N
          │
          ▼
     Sort by distance
          │
          ▼
       Top-K results
```

Approximate complexity:

```text
O(N × D)
```

where:

- `N` = number of vectors
- `D` = vector dimensionality

Brute Force provides an exact baseline for comparing the other search algorithms.

---

# Prerequisites

The following are required on Windows:

1. **MSYS2** — GCC/G++ compiler
2. **Git** — repository management
3. **Ollama** — embedding and LLM runtime
4. **PowerShell** — included with Windows
5. **SQLite** — already included in the repository

You do **not** need to install SQLite separately.

SQLite is included under:

```text
third_party/sqlite/
├── sqlite3.c
├── sqlite3.h
├── sqlite3ext.h
└── shell.c
```

---

# Step-by-Step Setup — Windows

## Step 1 — Install MSYS2

MSYS2 provides the GCC/G++ compiler required to build VectorForge.

### 1. Download MSYS2

Go to:

**https://www.msys2.org**

Download and install MSYS2.

The default installation path is recommended:

```text
C:\msys64
```

### 2. Open MSYS2 UCRT64

From the Windows Start Menu, open:

```text
MSYS2 UCRT64
```

### 3. Update MSYS2

Run:

```bash
pacman -Syu
```

If MSYS2 asks you to close the terminal, close it and reopen **MSYS2 UCRT64**.

Run the update again if required:

```bash
pacman -Syu
```

### 4. Install GCC/G++

Run:

```bash
pacman -S mingw-w64-ucrt-x86_64-gcc
```

### 5. Add GCC to Windows PATH

Press:

```text
Win + R
```

Enter:

```text
sysdm.cpl
```

Then:

```text
Advanced
   ↓
Environment Variables
   ↓
System Variables
   ↓
Path
   ↓
Edit
   ↓
New
```

Add:

```text
C:\msys64\ucrt64\bin
```

Click **OK** on all windows.

### 6. Verify Installation

Open a **new PowerShell** window.

Run:

```powershell
g++ --version
```

Also verify:

```powershell
gcc --version
```

---

# Step 2 — Install Git

Git is required to clone the VectorForge repository.

Download Git for Windows:

**https://git-scm.com/download/win**

Install it using the default settings.

Verify:

```powershell
git --version
```

Example:

```text
git version 2.x.x
```

---

# Step 3 — Install Ollama

Ollama is used for:

1. Generating document embeddings
2. Generating RAG answers

Download Ollama for Windows:

**https://ollama.com**

Install Ollama.

After installation, Ollama normally runs in the background.

---

## Step 3.1 — Install the Embedding Model

Open PowerShell:

```powershell
ollama pull nomic-embed-text
```

VectorForge uses this model to convert documents and questions into vectors.

Expected embedding size:

```text
768 dimensions
```

---

## Step 3.2 — Install the LLM

Pull the language model:

```powershell
ollama pull llama3.2
```

This model is used by the RAG pipeline to generate answers using retrieved document context.

---

## Step 3.3 — Verify Ollama

Run:

```powershell
ollama list
```

You should see:

```text
nomic-embed-text
llama3.2
```

If Ollama is not already running, start it with:

```powershell
ollama serve
```

---

## Ollama Models Used

| Model | Purpose |
|---|---|
| `nomic-embed-text` | Converts text into 768D embeddings |
| `llama3.2` | Generates answers for the RAG pipeline |

---

# Step 4 — Clone the Repository

Open PowerShell.

Clone the repository:

```powershell
git clone https://github.com/YOUR_USERNAME/VectorForge.git
```

Move into the project:

```powershell
cd VectorForge
```

Replace `YOUR_USERNAME` with your actual GitHub username.

---

# Step 5 — Verify Project Structure

After cloning, the project should look approximately like:

```text
VectorForge/
│
├── main.cpp
├── index.html
├── README.md
│
├── include/
│   ├── bruteforce.h
│   ├── chunker.h
│   ├── demo_data.h
│   ├── demo_routes.h
│   ├── distance_utils.h
│   ├── document_db.h
│   ├── document_routes.h
│   ├── hnsw.h
│   ├── httplib.h
│   ├── json_utils.h
│   ├── kdtree.h
│   ├── logger.h
│   ├── ollama_client.h
│   ├── rag.h
│   ├── server_routes.h
│   ├── storage_manager.h
│   ├── vector_db.h
│   └── vector_item.h
│
├── src/
│   ├── bruteforce.cpp
│   ├── chunker.cpp
│   ├── demo_data.cpp
│   ├── demo_routes.cpp
│   ├── distance_utils.cpp
│   ├── document_db.cpp
│   ├── document_routes.cpp
│   ├── hnsw.cpp
│   ├── json_utils.cpp
│   ├── kdtree.cpp
│   ├── logger.cpp
│   ├── ollama_client.cpp
│   ├── rag.cpp
│   ├── server_routes.cpp
│   ├── storage_manager.cpp
│   └── vector_db.cpp
│
├── data/
│   └── .gitkeep
│
├── uploads/
│   └── .gitkeep
│
├── tests/
│   ├── run_tests.ps1
│   ├── test_framework.h
│   ├── test_main.cpp
│   ├── test_core.cpp
│   ├── test_storage.cpp
│   ├── test_api.cpp
│   └── test_eval.cpp
│
├── eval/
│   ├── run_eval.ps1
│   ├── rag_eval.cpp
│   ├── rag_metrics.h
│   ├── dataset.json
│   └── results/
│       └── baseline.json
│
└── third_party/
    ├── nlohmann/
    │   ├── json.hpp
    │   └── LICENSE.MIT
    └── sqlite/
        ├── sqlite3.c
        ├── sqlite3.h
        ├── sqlite3ext.h
        └── shell.c
```

---

# Step 6 — Compile SQLite

VectorForge uses a vendored copy of SQLite.

From the project root, run:

```powershell
gcc -c third_party/sqlite/sqlite3.c `
-Ithird_party/sqlite `
-o sqlite3.o
```

This creates:

```text
sqlite3.o
```

in the project root.

---

# Step 7 — Compile VectorForge

Compile the complete C++ project:

```powershell
g++ -std=c++17 -O2 `
main.cpp src/*.cpp sqlite3.o `
-Iinclude -Ithird_party -Ithird_party/sqlite `
-o db.exe -lws2_32
```

### Command Explanation

```text
-std=c++17
```

Uses C++17.

```text
-O2
```

Enables compiler optimizations.

```text
main.cpp src/*.cpp
```

Compiles the modular VectorForge backend.

```text
sqlite3.o
```

Links the SQLite implementation.

```text
-Iinclude
```

Adds the project header directory.

```text
-Ithird_party
```

Adds the vendored third-party headers (nlohmann/json, used for all JSON parsing and output).

```text
-Ithird_party/sqlite
```

Adds the SQLite header directory.

```text
-lws2_32
```

Links Windows Winsock support required by the HTTP server.

After successful compilation:

```text
db.exe
```

will be created.

---

# Step 8 — Run VectorForge

You need Ollama and VectorForge running.

## Terminal 1 — Start Ollama

If Ollama is not already running:

```powershell
ollama serve
```

Keep this terminal open.

If Ollama is already running in the Windows system tray, you can skip this step.

---

## Terminal 2 — Start VectorForge

Open another PowerShell window.

Go to the project:

```powershell
cd VectorForge
```

Run:

```powershell
.\db.exe
```

You should see something similar to:

```text
2026-12-17T10:15:03.101Z INFO  [Storage] database opened: data/vectorforge.db (journal: wal)
2026-12-17T10:15:03.164Z INFO  [Main] === VectorForge === http://localhost:8080
2026-12-17T10:15:03.164Z INFO  [Main] restored 21 vectors (16 dims) and 9 documents (11 chunks) | HNSW + KD-Tree + BruteForce
2026-12-17T10:15:03.164Z INFO  [Main] chunking: 100 words, 15 overlap, sentences strategy
2026-12-17T10:15:03.164Z INFO  [Main] retrieval: top 3 chunks, max cosine distance 0.5, max 1500 context words
2026-12-17T10:15:03.170Z INFO  [Main] Ollama ONLINE | embed model: nomic-embed-text | gen model: llama3.2
```

The exact counts depend on the contents of your SQLite database. Every request is then logged on its own line (see [Logging](#logging)).

---

# Step 9 — Open the Web UI

Open your browser:

```text
http://localhost:8080
```

The VectorForge web interface should now be available.

---

# Using the Application

## Tab 1 — Search

The Search tab works with the 16-dimensional demo vectors.

Try concepts such as:

```text
binary tree
sushi
basketball
calculus
```

### Choose Algorithm

```text
HNSW
KD-Tree
Brute Force
```

### Choose Distance Metric

```text
Cosine
Euclidean
Manhattan
```

Click:

```text
⚡ SEARCH
```

to perform the search.

You can also click:

```text
▶ COMPARE ALL ALGOS
```

to compare the latency of all three search algorithms.

---

## PCA Visualization

The scatter plot provides a 2D visualization of the demo vector space.

The demo vectors represent semantic categories such as:

```text
CS
Math
Food
Sports
```

The visualization provides an intuitive way to see how vectors occupy different regions of the embedding space.

---

# Tab 2 — Documents

The Documents tab allows you to insert real text and generate embeddings using Ollama.

### Workflow

```text
Text
 │
 ▼
Chunking
 │
 ▼
Ollama
 │
 ▼
768D Embedding
 │
 ▼
DocumentDB
 │
 ├── HNSW
 └── Brute Force
```

### Steps

1. Enter a document title.

Example:

```text
Operating Systems Notes
```

2. Paste your document text.

3. Click:

```text
⚡ EMBED & INSERT
```

4. VectorForge splits long documents into overlapping chunks.

5. Each chunk receives its own 768-dimensional embedding.

6. The chunks are inserted into DocumentDB.

Default chunking configuration (configurable, see [Chunking Strategies, Size and Overlap](#chunking-strategies-size-and-overlap)):

```text
Strategy    = sentences (chunks start and end at sentence boundaries)
Chunk size  = up to 100 words
Overlap     = up to 15 words (whole sentences)
```

---

# Tab 3 — Ask AI

The Ask AI tab provides the RAG pipeline.

First insert documents using the Documents tab.

Then enter a question.

Example:

```text
What is dynamic programming?
```

To answer from one document only, choose it in the **All documents** list above the button (it sends a `docIds` filter, see [Filtering by Document](#filtering-by-document-metadata-filters)). The list is refreshed each time you open the tab. If no passage of the chosen document is close enough to the question, the answer says so and comes from the model's general knowledge.

Click:

```text
🤖 ASK AI
```

---

## RAG Pipeline

Behind the scenes:

```text
1. User Question
        │
        ▼
2. nomic-embed-text
        │
        ▼
3. 768D Query Vector
        │
        ▼
4. DocumentDB Search
        │
        ▼
5. Retrieve Relevant Chunks (top k within maxDistance,
   near duplicates removed, within the word budget)
        │
        ▼
6. Build Prompt with numbered sources [1], [2], ...
        │
        ▼
7. llama3.2
        │
        ▼
8. Generated Answer citing its sources, e.g. "... oxygen [1]."
```

The retrieved chunks are given to the LLM as numbered sources. The prompt tells it that the sources are the authority on what the documents say, to cite the source number after each fact, and to say so when the sources do not contain the answer instead of making one up. When nothing relevant is retrieved, the question is sent on its own and the model answers from its general knowledge.

The UI shows the retrieved chunks as #1, #2, ..., the same numbers the answer cites.

---

# SQLite Persistence

One of the major features added in Sprint 2 is persistent storage.

VectorForge stores vector data in:

```text
data/vectorforge.db
```

The database stores information such as:

```text
ID
Metadata
Category
Embedding
```

The SQLite schema is:

```sql
CREATE TABLE vectors (
    id INTEGER PRIMARY KEY,
    metadata TEXT,
    category TEXT,
    embedding TEXT
);

-- one row per document chunk
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,      -- chunk title, e.g. "Cells [2/3]"
    chunk_text TEXT NOT NULL,
    embedding TEXT NOT NULL,
    doc_id INTEGER,              -- metadata columns (Sprint 4); added to
    doc_title TEXT,              -- older databases automatically on startup
    chunk_index INTEGER,
    chunk_count INTEGER,
    source_type TEXT,
    original_file TEXT,
    created_at TEXT
);
```

---

## Vector Insert Persistence

When a vector is inserted, it is written to SQLite **first** and only then added to memory, so a failed write never leaves a vector that exists in memory but disappears on restart:

```text
POST /insert
      │
      ▼
   VectorDB
      │
      ▼
StorageManager ──► SQLite        (failure → 500 storage_error, nothing changed)
      │
      ▼
In-memory store
      ├── Brute Force
      ├── KD-Tree
      └── HNSW
```

---

## Startup Restoration

When VectorForge starts:

```text
Application Start
       │
       ▼
Open SQLite
       │
       ▼
Initialize Schema
       │
       ▼
Load Persisted Vectors
       │
       ▼
VectorDB
       │
       ├── Brute Force rebuilt
       ├── KD-Tree rebuilt
       └── HNSW rebuilt
```

The next available ID is also restored. It is computed from `MAX(id)` in the table, not only from the rows that loaded, so a row skipped as malformed still reserves its ID and is never overwritten by a new insert. Inserts use plain `INSERT` (not `INSERT OR REPLACE`): an ID collision is an error, never a silent overwrite.

For example:

```text
Before restart:
1
2
3
...
21
```

After restart:

```text
nextId = 22
```

The next inserted vector receives:

```text
ID = 22
```

---

## Persistent Delete

Deleting a vector removes it from:

```text
VectorDB memory
     │
     ├── Brute Force
     ├── KD-Tree
     └── HNSW

SQLite
```

This keeps the persistent database and in-memory indexes synchronized.

---

## Transactions and Concurrency

**Atomic document inserts.** `POST /doc/insert` splits a long text into several chunks. All of them are written in one SQLite transaction (`DocumentDB::insertBatch`): if any chunk fails to save, the whole transaction is rolled back and the API returns `500 storage_error` with *"none of its N chunk(s) were stored"*. A document is never left half-stored, and no IDs are used up by the failed attempt.

**One lock around the connection.** VectorDB and DocumentDB share one SQLite connection. `StorageManager` guards it with a mutex, and a `StorageManager::Transaction` (RAII: rolls back on destruction unless `commit()` succeeded) holds that lock for its whole lifetime. Without this, a vector saved by another request while a document transaction was open would join that transaction and be rolled back with it.

**WAL journal.** The database is opened with `PRAGMA journal_mode=WAL` and a 5-second busy timeout, so a reader (for example the `sqlite3` CLI) does not block the server, and a briefly locked database is retried instead of failing at once.

> **Backups:** with WAL, recent writes can live in `data/vectorforge.db-wal` until SQLite checkpoints them. Stop the server before copying the database, or copy `vectorforge.db`, `vectorforge.db-wal` and `vectorforge.db-shm` together.

---

# REST API Reference

The server exposes a REST API at:

```text
http://localhost:8080
```

## Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN vector search |
| `POST` | `/insert` | Insert a vector |
| `POST` | `/bulk-insert` | Insert up to 1000 vectors at once: `{"items":[{...}, ...]}`, all or nothing |
| `DELETE` | `/delete/:id` | Delete a vector by ID |
| `GET` | `/items?offset=0&limit=100` | List vectors, ordered by id (paging optional) |
| `GET` | `/items/count` | `{"count": n}` |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare all three algorithms |
| `GET` | `/hnsw-info` | HNSW graph structure and layer statistics |
| `GET` | `/stats` | Database statistics |

---

## Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` + optional fields below | Chunk, embed and store a document |
| `GET` | `/doc/list?offset=0&limit=100` | — | List stored chunks with their metadata, ordered by id (paging optional) |
| `GET` | `/doc/documents?offset=0&limit=50` | — | List whole documents (one entry per document) |
| `GET` | `/doc/count` | — | `{"documents": n, "chunks": m}` |
| `DELETE` | `/doc/delete/:id` | — | Delete one chunk |
| `POST` | `/doc/bulk-delete` | `{"ids":[chunk ids], "docIds":[document ids]}` | Delete many chunks/documents, all or nothing |
| `POST` | `/doc/search` | `{"question":"...", "k":3, "maxDistance":0.5, "filter":{...}}` (all but `question` optional) | Semantic document search |
| `POST` | `/doc/ask` | `{"question":"...", "k":3, "maxDistance":0.5, "maxContextWords":1500, "filter":{...}}` (all but `question` optional) | RAG: retrieve + generate, with cited sources |
| `GET` | `/status` | — | Ollama status and model information |

### Documents and Metadata

`/doc/insert` splits the text into chunks and stores them as **one document**. Its `docId` is the id of its first chunk, and each chunk records:

| Field | Meaning |
|---|---|
| `docId`, `docTitle` | The document the chunk belongs to |
| `chunk`, `chunks` | Position, e.g. chunk `2` of `3` (the chunk `title` stays `"Title [2/3]"`) |
| `sourceType` | Optional on insert, e.g. `"md"`, `"pdf"`; default `"text"` |
| `originalFile` | Optional on insert: the uploaded file name |
| `createdAt` | UTC insert time (`null` for documents stored before Sprint 4) |

Optional `/doc/insert` fields:

```json
{"title": "Cells", "text": "...", "sourceType": "md", "originalFile": "cells.md",
 "chunkWords": 120, "overlapWords": 20, "chunkStrategy": "paragraphs"}
```

The response adds `docId`, `chunkWords`, `overlapWords` and `chunkStrategy` to `ids`, `chunks` and `dims`. `/doc/list`, `/doc/search` and `/doc/ask` include the metadata (`docId`, `docTitle`, ...) with each chunk.

Databases created before these fields existed are migrated automatically on startup. Old chunks get their document worked out from their `"Title [i/n]"` names.

### Chunking Strategies, Size and Overlap

`chunkStrategy` decides where chunks start and end; `chunkWords` is the most words in a chunk:

| Strategy | Chunks | Overlap |
|---|---|---|
| `sentences` (default) | Whole sentences, as many as fit in `chunkWords` | The trailing whole sentences that fit in `overlapWords` are repeated at the start of the next chunk |
| `paragraphs` | Like `sentences`, but a paragraph break (blank line) also ends a chunk that is at least half full | As `sentences` |
| `words` | Windows of exactly `chunkWords` words, which can cut sentences in half (the only strategy before Sprint 5) | Exactly `overlapWords` words |

- Server defaults: `sentences`, `100` / `15`, or the `VF_CHUNK_STRATEGY` / `VF_CHUNK_WORDS` / `VF_CHUNK_OVERLAP` environment variables (invalid values are logged and ignored).
- Per request: `chunkStrategy`, `chunkWords` and `overlapWords` in the `/doc/insert` body.
- Limits: `chunkWords` 10–1000; `overlapWords` 0 to half of `chunkWords`.
- A text of at most `chunkWords` words is stored unchanged as one chunk. A single sentence longer than `chunkWords` is cut into word windows.
- A sentence ends at `.`, `!` or `?` followed by a space and an upper-case letter, digit or quote, or at a paragraph break. Decimals (`0.5`) and abbreviations followed by lower case (`E. coli`) do not end sentences; an abbreviation followed by a capital (`Dr. Smith`) does, which only moves a chunk boundary.
- Chunking applies when a document is inserted. Documents stored earlier keep their chunks; insert them again to re-chunk them.

```powershell
$env:VF_CHUNK_WORDS = "120"; $env:VF_CHUNK_OVERLAP = "20"
.\db.exe

# the behaviour before Sprint 5 Task 5:
$env:VF_CHUNK_STRATEGY = "words"; $env:VF_CHUNK_WORDS = "250"; $env:VF_CHUNK_OVERLAP = "30"
```

The defaults were chosen with the evaluation harness (see [Chunking Results](#sprint-5-task-5-chunking-strategies)). Smaller chunks mean more embedding calls when inserting: a 1,000-word document becomes about 13 chunks instead of 5.

### Retrieval Settings (top-K and similarity threshold)

`/doc/search` and `/doc/ask` retrieve up to `k` chunks whose **cosine distance** to the question is at most `maxDistance`: `0` means identical, larger means less similar. Chunks further away are left out, so a question about something no document covers gets no context, and `/doc/ask` answers from the model's own knowledge.

- Server defaults: `k = 3`, `maxDistance = 0.5`, or the `VF_RAG_TOP_K` / `VF_RAG_MAX_DISTANCE` environment variables (invalid values are logged and ignored).
- Per request: `"k"` and `"maxDistance"` in the body; both responses report the values used.
- Limits: `k` 1–50; `maxDistance` greater than 0, at most 2.

```powershell
$env:VF_RAG_MAX_DISTANCE = "0.7"   # Sprint 4 behaviour: include weaker matches
.\db.exe
```

The default was chosen with the evaluation harness (see [Retrieval Settings Results](#sprint-5-task-2-retrieval-settings)). Until Sprint 5 it was a fixed `0.7`, which in practice let off-topic chunks into almost every prompt. A different embedding model or very different documents can shift distances: re-run the sweep before relying on the default.

### Context Selection, Sources and Citations

Before the chunks go into the prompt, `/doc/ask` (and `/doc/search`, without the word budget) applies two rules, implemented once in `retrieveContext()` in `src/rag.cpp` and shared with the evaluation harness:

- **Near duplicates are dropped.** A chunk is skipped when at least 90% of the 3-word sequences of the shorter text also appear in a chunk already chosen (case and punctuation ignored), for example the same document uploaded twice. Twice `k` candidates are searched so the next-best chunk can take its place. Chunks that only share their 30-word overlap are not duplicates.
- **A word budget caps the context:** `maxContextWords`, default 1500. Chunks are added in rank order until the next one would exceed it; a smaller chunk further down is not pulled ahead. The best chunk is always kept: if it alone is longer than the budget, it is cut and ends with `[...]`.

Why a budget: Ollama runs `llama3.2` with a **4096-token context window** by default (see `ollama ps`), much less than the model supports. A longer prompt is not rejected; its **beginning is silently cut**. In a test, a 6,000-word prompt was cut to about 2,050 tokens, which removed the instructions and the fact the question asked about. 1500 words of sources plus instructions and question stays under that limit, while the default `k = 3` with 100-word chunks uses at most about 300. Raise it only if you also raise Ollama's context length (for example `OLLAMA_CONTEXT_LENGTH`).

```powershell
$env:VF_RAG_MAX_CONTEXT_WORDS = "800"   # 100-20000; invalid values are logged and ignored
.\db.exe
```

The `/doc/ask` response numbers the sources and reports what was selected:

```json
{
  "answer": "Plants release oxygen as a by-product of photosynthesis [1].",
  "contexts": [{"id": 1, "title": "Photosynthesis", "text": "...", "distance": 0.21, "docId": 1, "docTitle": "Photosynthesis", "source": 1}],
  "citations": [1],
  "k": 3, "maxDistance": 0.5, "maxContextWords": 1500,
  "context": {"words": 31, "duplicatesDropped": 1, "droppedForBudget": 0, "truncated": false}
}
```

- `source`: the number this chunk has in the prompt; `contexts[i]` is source `i + 1`.
- `citations`: the source numbers the answer cites, in order of first mention. Numbers that are not a source (such as `[2010]` or `[7]` with two sources) are left out.
- `context`: words of source text in the prompt, near duplicates dropped, chunks left out for the budget, and whether the first chunk was cut.

Citations come from a small local model: they are usually right (93% in the evaluation) but not guaranteed, so check the cited chunk when it matters.

### Filtering by Document (metadata filters)

`/doc/search` and `/doc/ask` can be limited to some documents with `"filter"`:

```json
{"question": "What is the staging server called?", "filter": {"docIds": [2]}}
{"question": "...", "filter": {"sourceTypes": ["pdf", "md"]}}
{"question": "...", "filter": {"docIds": [1, 2], "sourceTypes": ["md"]}}
```

- `docIds`: documents to search, as listed by `GET /doc/documents`. `sourceTypes`: the `sourceType` given at insert (`text` by default).
- A chunk must match every list given; within a list, any value matches. Lists must not be empty; at most 1000 values each.
- A `docId` that does not exist is a `404 not_found`; a malformed filter is a `400 invalid_argument`. A `sourceType` nobody uses simply matches nothing.
- `k`, `maxDistance`, duplicate removal and the word budget apply as usual, within the filtered chunks.
- Responses include `"filter"` as applied (duplicate ids removed), or `null`.

A filtered search does not use the HNSW index. It compares the question with every chunk that matches the filter (exact search). The index only returns the nearest chunks overall, so filtering its results afterwards would miss a chosen document whose chunks rank below other documents'. An exact scan of the matching chunks is fast at this scale: it is what brute force search does for small collections anyway.

This is what makes "ask about this document" work when documents are alike: two handbooks that both name a "staging server" get mixed in an unfiltered answer, while `{"docIds":[2]}` answers from the second one only.

### Bulk Operations

Both bulk endpoints are **all or nothing**, in one SQLite transaction:

- `POST /bulk-insert` checks every item first. One bad item gives `400` naming it (`"items[3]: need 16D embedding, got 2D; nothing was stored"`).
- `POST /doc/bulk-delete` answers `404` if any id does not exist, lists them, and deletes nothing:

```json
{"error": "some ids do not exist; nothing was deleted", "code": "not_found",
 "missingIds": [42], "missingDocIds": []}
```

On success it returns `{"deleted": [chunk ids], "count": n}`. Each bulk request takes at most 1000 items or ids.

### Pagination

`/items` and `/doc/list` accept `offset` (≥ 0) and `limit` (1–1000). Without them they return everything, as before. They still return a plain JSON array, with the total in the `X-Total-Count` header. `/doc/documents` returns `{"documents": [...], "total", "offset", "limit"}` (default `limit` 50).

### Health Checks

| Endpoint | `200` | `503` |
|---|---|---|
| `GET /health` | Database usable (`status` is `ok`, or `degraded` if Ollama has a problem) | Database unusable |
| `GET /health/db` | Both tables can be queried | Database closed, or a table is missing/unreadable |
| `GET /health/ollama` | Ollama reachable and both models installed | Unreachable (`unavailable`) or a model missing (`degraded`, see `missingModels`) |

```json
{"status":"ok",
 "database":{"ok":true,"journalMode":"wal","vectorRows":21,"documentRows":30},
 "ollama":{"ok":true,"reachable":true,"latencyMs":15,
           "embedModel":{"name":"nomic-embed-text","installed":true},
           "genModel":{"name":"llama3.2","installed":true},"missingModels":[]},
 "vectors":21,"documents":30,"documentChunks":30}
```

A model counts as installed under its plain name or `:latest` (`llama3.2:1b` does not count as `llama3.2`). Health responses are reports, not errors, so they do not use the `{"error","code"}` shape.

---

## Responses and Errors

Every endpoint returns JSON (`Content-Type: application/json`).

**Success** returns HTTP `200` with a JSON object. The two list endpoints, `/items` and `/doc/list`, return a JSON array. Health endpoints use `200`/`503` with a health report (see Health Checks).

**Errors** always have the same shape, with the matching HTTP status:

```json
{"error": "need 16D vector, got 3D", "code": "invalid_argument"}
```

`error` is a human-readable message; `code` is stable and meant for programs.

| HTTP | `code` | When |
|---|---|---|
| `400` | `invalid_json` | Body is not valid JSON, or not a JSON object |
| `400` | `invalid_argument` | Missing field, wrong type (e.g. `"k":"3"`), value out of range, wrong vector size |
| `404` | `not_found` | Id does not exist, or unknown route (bulk delete also lists `missingIds` / `missingDocIds`) |
| `409` | `dimension_mismatch` | Embedding size differs from the stored documents (embedding model was changed) |
| `500` | `storage_error` | SQLite failed; memory and disk are left unchanged |
| `500` | `internal_error` | Unexpected server error (also logged) |
| `503` | `ollama_unavailable` | Ollama is unreachable or failed to embed/generate |

### Input Rules

| Parameter | Rule |
|---|---|
| `v` (query vector) | Exactly 16 comma-separated finite numbers |
| `embedding` | JSON array of exactly 16 finite numbers |
| `metadata` | Non-empty string; `category` is an optional string |
| `k` (vector search) | Integer from 1 to 1000 (default 5) |
| `k` (documents) | Integer from 1 to 50 (default 3, or `VF_RAG_TOP_K`) |
| `maxDistance` (documents) | Number greater than 0, at most 2 (default 0.5, or `VF_RAG_MAX_DISTANCE`) |
| `maxContextWords` (`/doc/ask`) | Integer from 100 to 20000 (default 1500, or `VF_RAG_MAX_CONTEXT_WORDS`) |
| `filter` (documents) | Object with `docIds` (integers >= 1, existing documents) and/or `sourceTypes` (strings of 1-32 characters); each list non-empty, at most 1000 values |
| `metric` | `cosine` (default), `euclidean` or `manhattan` |
| `algo` | `hnsw` (default), `kdtree` or `bruteforce` |
| `title`, `text`, `question` | Non-empty strings; `text` must contain at least one word |
| `chunkWords` / `overlapWords` | Integers: 10–1000 / 0 to half of `chunkWords` |
| `chunkStrategy` | `"sentences"` (default), `"paragraphs"` or `"words"` |
| `sourceType` / `originalFile` | Strings: 1–32 characters / at most 255 bytes |
| `offset` / `limit` | Integers: ≥ 0 / 1–1000 |
| `items` (bulk insert), `ids` + `docIds` (bulk delete) | 1 to 1000 entries |

---

# Logging

VectorForge writes one line per event to stderr:

```text
2026-12-17T10:16:41.512Z INFO  [HTTP] GET /search -> 200 (1 ms)
2026-12-17T10:16:44.020Z WARN  [HTTP] DELETE /delete/99 -> 404 (0 ms)
2026-12-17T10:16:50.733Z WARN  [Ollama] embed attempt 1/3 failed: cannot reach Ollama at 127.0.0.1:11434 (Could not establish connection)
```

Format: UTC timestamp, level, `[component]`, message. Requests answered with `4xx` are logged as `WARN`, `5xx` as `ERROR`.

Set the level with the `VF_LOG_LEVEL` environment variable: `debug`, `info` (default), `warn`, `error` or `off`.

```powershell
$env:VF_LOG_LEVEL = "warn"
.\db.exe
```

---

# Running the Tests

The automated test suite covers the indexes, storage and restore, SQLite and Ollama failures, input validation and the API contract. It uses a temporary database and a mock Ollama, so it needs neither Ollama nor `data/vectorforge.db`.

```powershell
.\tests\run_tests.ps1             # build and run everything
.\tests\run_tests.ps1 storage     # only tests whose name contains "storage"
```

Results: `PASS`, `FAIL`, or `XFAIL` for a known bug that is tracked but not yet fixed.

---

# Evaluating RAG Quality

`eval/` measures how well the document pipeline retrieves and answers, so changes to retrieval, prompts or chunking can be compared with numbers instead of impressions. Unlike the tests, it needs Ollama running with both models. It never touches `data/vectorforge.db`: documents are loaded into an in-memory database.

```powershell
.\eval\run_eval.ps1                                   # full run (about 3-4 minutes)
.\eval\run_eval.ps1 --no-generate                     # retrieval only (about 30 seconds)
.\eval\run_eval.ps1 --k 5 --out eval/results/k5.json  # try a setting and save the results
.\eval\run_eval.ps1 --scope relevant                  # limit each question to its relevant documents (metadata filter)
.\eval\run_eval.ps1 --help                            # all options (k, max-dist, max-context-words, scope, chunking, seed, ...)

# retrieval-only grid: one row per (k, max-dist) pair, questions embedded once
.\eval\run_eval.ps1 --sweep-k 1,2,3,5 --sweep-max-dist 0.45,0.5,0.55,0.7
```

The harness runs the server's own code: `chunkText` → `embed` → `retrieveContext` → `buildRagPrompt` → `generate`, the same functions `/doc/ask` uses. Generation uses temperature 0 and a fixed seed.

**Dataset** (`eval/dataset.json`, `vectorforge-rag-v3` since Sprint 5 Task 5): 13 original documents plus an exact second copy of one of them (as if uploaded twice), with deliberate near-misses (photosynthesis vs respiration, TCP vs UDP). Most are 110–170 words; four are longer: two of about 500 words and two fictional multi-paragraph manuals of 860 and 1,080 words, added to compare chunking. It has 74 questions:

| Kind | Count | Purpose |
|---|---|---|
| `direct` | 33 | Ask about a fact in one document |
| `paraphrase` | 2 | Share few words with the source text |
| `private` | 29 | About fictional documents, so only the documents can answer them, not the model's own knowledge |
| `not-in-docs` | 6 | About a fictional document, but the answer is not in it: the right answer says so |
| `unanswerable` | 4 | No document is relevant; ideally nothing is retrieved |

Results recorded before Task 5 used v1 (44 questions) or v2 (51 questions, Tasks 3 and 4), so their numbers are not directly comparable with v3.

Each answerable question names an **evidence** phrase that the correct chunk must contain, **expected terms** the answer must mention (`|` separates alternatives), and optionally **reject terms** it must not contain (for example the textbook figure where the document gives a different one).

**Metrics:**

| Metric | Meaning |
|---|---|
| evidence recall@k | The chunk containing the answer is among the `k` retrieved. If chunking split the evidence so no chunk contains it whole, it counts as a miss ("evidence split by chunking") |
| hit@k | Any chunk of the right document is retrieved |
| MRR@k / full ranking | Average 1/rank of the evidence chunk, within the top `k` / over all chunks |
| context precision | Share of retrieved chunks that come from the right document |
| unanswerable noise | Share of unanswerable questions that still retrieved chunks |
| HNSW agreement | Overlap of the HNSW results with exact brute-force search |
| distances | Cosine distance of the evidence chunk, the best wrong-document chunk and the top hit on unanswerable questions; the data for choosing a threshold |
| not-in-docs abstention | Share of `not-in-docs` questions answered with "the documents do not cover this" rather than an invented answer (phrase match) |
| duplicate chunks | Retrieved chunks whose text repeats a chunk already in the same prompt |
| context words | Words of source text per prompt (p50/p95/max) |
| answer accuracy | Answers containing all expected terms and no reject term |
| wrong abstentions | Answerable questions answered with "the documents do not cover this" |
| citation rate / accuracy | Answers that cite a source; and of those whose evidence was retrieved, answers citing the chunk with the evidence |
| latency | p50/p95 for question embedding, search, generation and end to end |

## Baseline (Sprint 4 pipeline)

Recorded in `eval/results/baseline.json` on dataset v1 (the 11 documents and 44 questions before Task 3; this section and Task 2 use it) with `k=3`, `max-dist=0.7`, `250/30` chunking, `nomic-embed-text` + `llama3.2`, on the development machine (Windows):

| Metric | Value |
|---|---|
| Evidence recall@3 | 97.5% (39/40; misses "What is the rule of 72?", ranked 6th) |
| MRR@3 | 0.925 |
| Context precision | 52.5% |
| Unanswerable noise | 100% (every off-topic question still gets 3 chunks) |
| HNSW agreement with exact search | 100% |
| Evidence chunk distance | 0.173–0.533 (median 0.302) |
| Unanswerable top-1 distance | 0.540–0.572 |
| Answer accuracy | 100% (40/40) |
| Latency p50 / p95 | search 0.09 / 0.19 ms; embed 110 / 242 ms; generate 4.3 / 8.0 s; end to end 4.4 / 8.2 s |

What this says about the current pipeline:

- **Retrieval finds the right chunk** almost always, so most room for improvement is elsewhere.
- **The 0.7 threshold filters nothing.** Correct chunks score at most 0.533 and off-topic questions' best matches at least 0.540, so a lower threshold could drop noise. Sprint 5 Task 2 tuned this (below).
- **Half the context is from the wrong document,** because with `k=3` most questions have only one relevant chunk.
- **Generation dominates latency** (over 95% of end-to-end time).
- **Answer accuracy is at its ceiling,** partly because the model knows the common-knowledge answers itself (the missed "rule of 72" chunk was still answered correctly). The 5 `private` questions guard against regressions; measuring improvements in answers needs a harder answer set.

## Sprint 5 Task 2: Retrieval Settings

The sweep (`eval/results/sweep-250-30.json`, k 1–5 × max distance 0.45–0.7) shows:

| k | maxDist | Recall@k | Context precision | Unanswerable noise | Chunks per question |
|---|---|---|---|---|---|
| 3 | 0.70 (old default) | 97.5% | 52.5% | 100% | 3.00 |
| 3 | 0.60 | 97.5% | 52.5% | 100% | 3.00 |
| 3 | 0.55 | 97.5% | 62.1% | 50% | 2.43 |
| **3** | **0.50 (new default)** | **97.5%** | **73.8%** | **0%** | 1.98 |
| 3 | 0.45 | 97.5% | 81.6% | 0% | 1.75 (one answerable question gets no context) |
| 2 | 0.70 | 97.5% | 65.0% | 100% | 2.00 |
| 1 | 0.70 | 87.5% | 97.5% | 100% | 1.00 |

- **0.5 is the lowest cutoff that costs nothing.** The same holds with `120/20` and `60/10` chunking. At 0.45 one answerable question gets no context, and with `60/10` chunking recall drops from 100% to 97.5%.
- **k mostly trades precision for recall.** Above `k=2` recall does not rise on this dataset, but it has no questions needing two chunks, so `k` stays 3.
- **Full run at 0.5** (`eval/results/task2-k3-d0.5.json`): recall and answer accuracy are unchanged (97.5%, 40/40). Off-topic answers got better:

  | Question | Answer at 0.7 (irrelevant context in the prompt) | Answer at 0.5 (no context) |
  |---|---|---|
  | Who won the 2010 FIFA World Cup? | "There is no information about the 2010 FIFA World Cup in the text. Germany won…" (wrong) | "Spain won the 2010 FIFA World Cup, defeating Netherlands 1-0 in the final." |
  | What is the capital of Australia? | "There is no information provided in the given texts about the capital of Australia." | "Canberra." |

  Shorter prompts also made generation faster in this run (p50 4.3 s → 2.8 s), though latency varies between runs.
- **Caveats:** the 0.05 margin either side of 0.5 comes from 44 questions written for this project. Re-tune after changing the embedding model or adding very different documents.

## Sprint 5 Task 3: Context, Sources and Citations

Same settings (`k=3`, `max-dist=0.5`, `250/30` chunking), dataset v2. Before: the Task 2 pipeline (`eval/results/task3-before.json`). After: duplicate removal, the word budget and the citation prompt (`eval/results/task3-after.json`):

| Metric | Before | After |
|---|---|---|
| Evidence recall@3 | 97.7% | 97.7% |
| Context precision | 78.3% | 75.6% |
| Duplicate chunks in prompts | 8.4% (8 of 95) | **0%** |
| Context words p50 / max | 250 / 610 | 246 / 610 |
| Answer accuracy | 41/43 | 41/43 |
| Answers citing a source | 0% | **93.0%** |
| ... citing the chunk with the evidence | – | 92.9% |
| Citation of a non-existent source | – | 1 |
| Not-in-docs: says the documents lack it | 4/4 | 3/4 |
| Answerable, but says the documents lack it | 0 | 1 |
| Unanswerable noise | 0% | 0% |
| Generate latency p50 / p95 | 2.8 / 14.2 s | 5.4 / 13.0 s |

- **Every answer can now be traced to a chunk.** Before, the prompt told the model not to mention the context at all.
- **Duplicates are gone.** The questions about the twice-uploaded document had both copies in their prompt; now the next-best chunk takes the second place. That chunk is usually from another document, which is why context precision dips slightly: the copy counted as the "right document".
- **The budget changes nothing at the defaults** (the largest prompt has 610 words of sources); it guards against large `k`, large chunks or long documents overflowing Ollama's 4096-token window.
- **Remaining failures, as read from the answers:**
  - "How many ATP does aerobic respiration yield?" still gets the textbook "36-38 [1]" although source [1] says 30 to 32. The "follow the source" instruction did not override the model's prior; now the wrong figure even carries a citation.
  - "What is the rule of 72?" is a retrieval miss in both runs (only sourdough chunks are retrieved). Before, the model answered from its own knowledge despite the prompt; now it says the documents do not cover it, which is accurate about the sources it was given.
  - "Who is the operations lead?" is scored as invented, but the answer names nobody: it restates that the operations lead signs off purchases over 150 euros without saying the name is missing. The phrase-based detector cannot tell evasion from invention.
  - "What must happen before a deployment?" cites `[2]` with only one source and still misses the staging-server half of the answer, as before.
- **Latency:** answers are not longer (median 17 words in both runs), so the slower p50 is from the roughly 100 words of instructions added to every prompt, run-to-run variation, or both; this was not separated.

## Sprint 5 Task 4: Metadata Filters

`--scope relevant` gives each question a `docIds` filter with its relevant documents, as a user choosing "ask about this document" would (unanswerable questions have none and stay unfiltered). Compared with the unfiltered Task 3 run (`eval/results/task3-after.json`), at the same defaults (`eval/results/task4-scoped.json`):

| Metric | Unfiltered | Filtered to the relevant documents |
|---|---|---|
| Evidence recall@3 | 97.7% | 97.7% |
| Context precision | 75.6% | **100%** |
| Chunks in prompts / words p50 | 94 / 246 | 69 / 161 |
| Answer accuracy | 41/43 | 41/43 |
| Answerable, but says the documents lack it | 1 | 0 |
| Not-in-docs: says the documents lack it | 3/4 | 3/4 |
| Citing a source / the right source | 93.0% / 92.9% | 93.0% / 92.9% |
| Generate latency p50 / p95 | 5.4 / 13.0 s | 2.4 / 6.3 s |

- **The filter removes every chunk from other documents** and shortens prompts by about a third. Generation was faster in this run, though latency varies between runs.
- **Answers did not get more accurate on this dataset.** Its documents are mostly about different topics, so unfiltered retrieval already found the right one; the same three questions fail for the same reasons as in Task 3. The filter matters when documents are alike: the end-to-end check with two near-identical handbooks gets the right staging server from each only when filtered.
- **The distance cutoff still applies inside a filter.** "What is the rule of 72?" retrieves nothing even when limited to its document, because its answer chunk is at distance 0.533, just past 0.5 (the model then answers from its own knowledge, correctly). With `--max-dist 0.6` scoped recall is 100% (`--no-generate`). The default is unchanged: when you choose a document yourself, passing a higher `maxDistance` (such as `0.6`) is reasonable.

## Sprint 5 Task 5: Chunking Strategies

Retrieval only (`--no-generate`), dataset v3, `k=3`, `max-dist=0.5`; each answerable question is worth about 1.6 points:

| Strategy | Size / overlap | Chunks | Recall@3 | Context precision | MRR@3 | Private recall |
|---|---|---|---|---|---|---|
| words (old default) | 250 / 30 | 25 | 96.9% | 75.8% | 0.875 | 96.5% |
| words | 100 / 15 | 56 | 96.9% | 80.0% | 0.880 | 96.5% |
| words | 60 / 10 | 90 | 98.4% | 88.0% | 0.833 | 100% |
| sentences | 250 / 30 | 25 | 98.4% | 76.0% | 0.911 | 100% |
| sentences | 150 / 20 | 37 | 96.9% | 80.0% | 0.904 | 96.5% |
| **sentences (new default)** | **100 / 15** | 56 | **100%** | **83.1%** | **0.914** | **100%** |
| sentences | 60 / 10 | 89 | 93.8% | 87.0% | 0.831 | 93.1% |
| paragraphs | 250 / 30 | 29 | 93.8% | 75.5% | 0.883 | 89.7% |
| paragraphs | 100 / 15 | 57 | 98.4% | 81.5% | 0.898 | 96.5% |

Full runs with answers (`eval/results/task5-*.json`):

| | words 250/30 (old default) | sentences 250/30 | sentences 100/15 (new default) |
|---|---|---|---|
| Answer accuracy | 61/64 | 61/64 | **63/64** |
| Answerable, but says the documents lack it | 2 | 1 | 1 |
| Citing a source / the right source | 95.3% / 95.2% | 96.9% / 96.8% | 98.4% / 96.9% |
| Not-in-docs: says the documents lack it | 5/6 | 5/6 | 5/6 |
| Context words per prompt (p50) | 598 | 577 | **246** |
| Generate latency p50 | 5.9 s | 7.9 s | 6.2 s |

- **No evidence was ever split** by word windows: the overlap (10–30 words) is longer than every evidence phrase. Their weakness is elsewhere: a chunk can start mid-sentence, separating a number from what it describes, and the embedding of such a chunk matches its topic less well. Sentence chunks rank the right chunk higher (MRR 0.875 → 0.911 at the same size).
- **Misses in long documents were ranking problems.** With 250-word windows, "Where is bottled water stored?" ranked its chunk 4th, behind other chunks of the same manual, and the answer said the documents did not cover it. With 100-word sentence chunks every answer chunk is in the top 3.
- **Smaller, focused context also fixed the knowledge conflict** from Task 3: "How many ATP…?" is now answered "30 to 32 ATP [1]" as the source says, where with 600-word prompts the model gave the textbook 36–38. The one remaining wrong answer gives only half of a two-part answer, as in every run since Task 3.
- **Paragraphs did not help**: on these documents, ending chunks at paragraph breaks mostly made chunks smaller and less complete. **Very small chunks** (60 words) lose recall with sentences, since a chunk no longer holds a fact's context.
- **The distance cutoff still fits**: with the new chunks, 0.45 and 0.5 keep every answer chunk with no off-topic retrieval, and 0.55 lets every unanswerable question through (`eval/results/task5-sweep-sentences-100.json`). The default stays 0.5.
- **Cost**: 2.2 times as many chunks, so 2.2 times the embedding calls when inserting documents (about 0.1–0.25 s each on the development machine).

**Reproducibility:** retrieval metrics are identical between runs (embeddings are deterministic). Answers are nearly identical: 43 of 44 matched word for word in a repeat run, because Ollama does not guarantee bit-identical output even at temperature 0. Latency varies with machine load; the first run after Ollama starts can be much slower.

---

# Example API Requests

## Search via curl

```powershell
curl.exe "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

---

## Insert a Vector

```powershell
curl.exe -X POST http://localhost:8080/insert `
  -H "Content-Type: application/json" `
  -d '{"metadata":"Test vector","category":"cs","embedding":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.1,0.2,0.3,0.4,0.5,0.6,0.7]}'
```

---

## Delete a Vector

```powershell
curl.exe -X DELETE http://localhost:8080/delete/21
```

---

## Insert a Document

```powershell
curl.exe -X POST http://localhost:8080/doc/insert `
  -H "Content-Type: application/json" `
  -d '{"title":"Operating Systems","text":"Operating systems manage hardware resources and provide services to applications."}'
```

---

## Ask a Question

```powershell
curl.exe -X POST http://localhost:8080/doc/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"What is an operating system?","k":3}'
```

---

# Project Structure

```text
VectorForge/
│
├── main.cpp
├── index.html
├── README.md
│
├── include/
│   ├── bruteforce.h
│   ├── chunker.h
│   ├── demo_data.h
│   ├── demo_routes.h
│   ├── distance_utils.h
│   ├── document_db.h
│   ├── document_routes.h
│   ├── hnsw.h
│   ├── httplib.h
│   ├── json_utils.h
│   ├── kdtree.h
│   ├── logger.h
│   ├── ollama_client.h
│   ├── rag.h
│   ├── server_routes.h
│   ├── storage_manager.h
│   ├── vector_db.h
│   └── vector_item.h
│
├── src/
│   ├── bruteforce.cpp
│   ├── chunker.cpp
│   ├── demo_data.cpp
│   ├── demo_routes.cpp
│   ├── distance_utils.cpp
│   ├── document_db.cpp
│   ├── document_routes.cpp
│   ├── hnsw.cpp
│   ├── json_utils.cpp
│   ├── kdtree.cpp
│   ├── logger.cpp
│   ├── ollama_client.cpp
│   ├── rag.cpp
│   ├── server_routes.cpp
│   ├── storage_manager.cpp
│   └── vector_db.cpp
│
├── data/
│   └── .gitkeep
│
├── uploads/
│   └── .gitkeep
│
├── tests/
│   ├── run_tests.ps1
│   ├── test_framework.h
│   ├── test_main.cpp
│   ├── test_core.cpp
│   ├── test_storage.cpp
│   ├── test_api.cpp
│   └── test_eval.cpp
│
├── eval/
│   ├── run_eval.ps1
│   ├── rag_eval.cpp
│   ├── rag_metrics.h
│   ├── dataset.json
│   └── results/
│       └── baseline.json
│
└── third_party/
    ├── nlohmann/
    │   ├── json.hpp
    │   └── LICENSE.MIT
    └── sqlite/
        ├── sqlite3.c
        ├── sqlite3.h
        ├── sqlite3ext.h
        └── shell.c
```

---

# Core Components

| Component | Responsibility |
|---|---|
| **VectorDB** | Main vector database and index coordination |
| **BruteForce** | Exact nearest-neighbor search |
| **KDTree** | Exact spatial search for lower-dimensional vectors |
| **HNSW** | Approximate nearest-neighbor graph search |
| **StorageManager** | SQLite connection, schema, persistence, loading, and deletion |
| **DocumentDB** | Stores document chunks and performs semantic retrieval |
| **OllamaClient** | Communicates with Ollama for embeddings and generation |
| **Document Routes** | Document ingestion, search, deletion, and RAG |
| **Server Routes** | Vector search, insert, delete, benchmark, statistics, and HNSW APIs |
| **Chunker** | Splits documents into overlapping text chunks |
| **JSON utils** | Request parsing/validation and the JSON response contract (nlohmann/json) |
| **Logger** | Timestamped, levelled, thread-safe logging and the HTTP access log |
| **Web UI** | Search, visualization, benchmarking, documents, and RAG interface |

---

# Algorithm Comparison

| Algorithm | Type | Main Characteristics |
|---|---|---|
| **Brute Force** | Exact | Simple baseline and exact results |
| **KD-Tree** | Exact | Spatial partitioning, useful for lower-dimensional data |
| **HNSW** | Approximate | Graph-based search, useful for high-dimensional embeddings |

### Brute Force

```text
Complexity ≈ O(N × D)
```

Every vector is compared with the query.

### KD-Tree

Uses recursive space partitioning and pruning.

### HNSW

Uses a multilayer graph to navigate through the vector space.

---

# Distance Metrics

VectorForge supports three distance functions.

## Cosine Distance

Measures the angular difference between vectors.

Useful for:

```text
Text embeddings
Semantic similarity
Document retrieval
RAG
```

---

## Euclidean Distance

Measures straight-line distance.

```text
d(x,y) = √Σ(xᵢ-yᵢ)²
```

---

## Manhattan Distance

Measures the sum of absolute coordinate differences.

```text
d(x,y) = Σ|xᵢ-yᵢ|
```

---

# Common Issues

| Problem | Solution |
|---|---|
| `g++: command not found` | Add `C:\msys64\ucrt64\bin` to Windows PATH |
| `gcc: command not found` | Add the MSYS2 UCRT64 bin directory to PATH |
| SQLite linker errors | Recompile `sqlite3.o` |
| `nlohmann/json.hpp: No such file or directory` | Add `-Ithird_party` to the compile command |
| `undefined reference to WSA...` | Make sure `-lws2_32` is included |
| `Ollama: OFFLINE` | Start Ollama with `ollama serve` |
| Embedding takes a long time | Ollama may be downloading/loading the model |
| Model not found | Run `ollama list` and `ollama pull <model>` |
| Browser cannot connect | Make sure `db.exe` is running |
| Port 8080 already in use | Find and terminate the process using port 8080 |
| RAG response is slow | Local LLM inference depends on available CPU/GPU resources |
| Vector data disappears after restart | Check that `data/vectorforge.db` exists and SQLite was included during compilation |

---

# Port 8080 Already in Use

Check which process is using port 8080:

```powershell
netstat -ano | findstr :8080
```

You may see:

```text
TCP    0.0.0.0:8080    0.0.0.0:0    LISTENING    12345
```

Terminate the process:

```powershell
taskkill /PID 12345 /F
```

Replace `12345` with the actual PID.

---

# Using a Smaller LLM

If `llama3.2` is too slow, you can use a smaller model.

Pull:

```powershell
ollama pull llama3.2:1b
```

Then update the generation model in:

```text
include/ollama_client.h
```

Change:

```cpp
std::string genModel = "llama3.2";
```

to:

```cpp
std::string genModel = "llama3.2:1b";
```

Recompile:

```powershell
g++ -std=c++17 -O2 main.cpp src/*.cpp sqlite3.o `
-Iinclude -Ithird_party -Ithird_party/sqlite `
-o db.exe -lws2_32
```

Then restart VectorForge.

---

# Learning Goals

This project demonstrates the concepts behind modern vector search systems.

```text
Data Structures
      │
      ├── KD-Tree
      ├── Graphs
      └── Priority Queues

Algorithms
      │
      ├── Nearest Neighbor Search
      ├── HNSW
      └── Vector Similarity

Systems Programming
      │
      ├── C++
      ├── Multithreading
      └── HTTP Server

Database Systems
      │
      ├── SQLite
      ├── Persistence
      └── Data Restoration

Machine Learning
      │
      ├── Embeddings
      ├── Semantic Search
      └── RAG

AI Systems
      │
      ├── Ollama
      ├── LLM Inference
      └── Retrieval-Augmented Generation
```

---

# License

MIT — use this project for learning, experimentation, and development.
