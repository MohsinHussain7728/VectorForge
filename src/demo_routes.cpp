#include "demo_routes.h"

#include "json_utils.h"
#include "distance_utils.h"

#include <algorithm>

static const int kMaxK = 1000;

struct SearchQuery
{
    std::vector<float> v;
    int k = 5;
    std::string metric = "cosine";
    std::string algo = "hnsw";
};

// Validates ?v=..&k=..&metric=..&algo=.. ; on error sends 400 and returns false.
static bool parseSearchQuery(const httplib::Request &req, int dims, SearchQuery &q,
                             httplib::Response &res)
{
    auto bad = [&](const std::string &msg) {
        sendError(res, 400, err::InvalidArgument, msg);
        return false;
    };
    if (!req.has_param("v"))
        return bad("missing query vector 'v' (" + std::to_string(dims) + " comma-separated numbers)");
    if (!parseVecStrict(req.get_param_value("v"), q.v))
        return bad("'v' must be comma-separated finite numbers");
    if ((int)q.v.size() != dims)
        return bad("need " + std::to_string(dims) + "D vector, got " + std::to_string(q.v.size()) + "D");
    if (req.has_param("k") &&
        (!parseIntStrict(req.get_param_value("k"), q.k) || q.k < 1 || q.k > kMaxK))
        return bad("'k' must be an integer from 1 to " + std::to_string(kMaxK));
    if (req.has_param("metric")) {
        q.metric = req.get_param_value("metric");
        if (q.metric != "cosine" && q.metric != "euclidean" && q.metric != "manhattan")
            return bad("'metric' must be one of: cosine, euclidean, manhattan");
    }
    if (req.has_param("algo")) {
        q.algo = req.get_param_value("algo");
        if (q.algo != "hnsw" && q.algo != "kdtree" && q.algo != "bruteforce")
            return bad("'algo' must be one of: hnsw, kdtree, bruteforce");
    }
    return true;
}

// Parses the id captured by a /.../(\d+) route; sends 400 if it does not fit an int.
// Validates one {"metadata","category","embedding"} object, as used by
// /insert and by each element of /bulk-insert. On error sets `why`.
static bool parseVectorItem(const Json &obj, int dims, VectorDB::NewVector &out, std::string &why)
{
    if (!obj.is_object()) {
        why = "must be a JSON object";
        return false;
    }
    if (getString(obj, "metadata", out.meta) != FieldStatus::Ok || out.meta.empty()) {
        why = "\"metadata\" must be a non-empty string";
        return false;
    }
    out.cat.clear();
    if (getString(obj, "category", out.cat) == FieldStatus::Invalid) {
        why = "\"category\" must be a string";
        return false;
    }
    if (getFloatArray(obj, "embedding", out.emb) != FieldStatus::Ok) {
        why = "\"embedding\" must be an array of " + std::to_string(dims) + " finite numbers";
        return false;
    }
    if ((int)out.emb.size() != dims) {
        why = "need " + std::to_string(dims) + "D embedding, got " + std::to_string(out.emb.size()) + "D";
        return false;
    }
    return true;
}

static const int kMaxBulkItems = 1000;

static bool parseIdParam(const httplib::Request &req, int &id, httplib::Response &res)
{
    if (parseIntStrict(req.matches[1], id))
        return true;
    sendError(res, 400, err::InvalidArgument, "invalid id");
    return false;
}

void registerDemoRoutes(
    httplib::Server &svr,
    VectorDB &db,
    int dims)
{
    // GET /search?v=..&k=5&metric=cosine&algo=hnsw
    svr.Get("/search", [&, dims](const httplib::Request &req, httplib::Response &res)
            {
        cors(res);
        SearchQuery q;
        if (!parseSearchQuery(req, dims, q, res))
            return;

        auto out = db.search(q.v, q.k, q.metric, q.algo);
        Json results = Json::array();
        for (auto &h : out.hits)
            results.push_back({{"id", h.id},
                               {"metadata", h.meta},
                               {"category", h.cat},
                               {"distance", roundTo(h.dist, 6)},
                               {"embedding", roundedArray(h.emb, 4)}});
        sendJson(res, {{"results", results},
                       {"latencyUs", out.us},
                       {"algo", out.algo},
                       {"metric", out.metric}}); });

    // POST /insert {"metadata":"...","category":"...","embedding":[...]}
    svr.Post("/insert", [&, dims](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        Json body;
        if (!parseJsonBody(req, res, body))
            return;

        VectorDB::NewVector item;
        std::string why;
        if (!parseVectorItem(body, dims, item, why)) {
            sendError(res, 400, err::InvalidArgument, why);
            return;
        }

        int id = db.insert(item.meta, item.cat, item.emb, getDistFn("cosine"));
        if (id < 0) {
            sendError(res, 500, err::StorageError, "failed to persist vector");
            return;
        }
        sendJson(res, {{"id", id}}); });

    // POST /bulk-insert {"items":[{"metadata":..,"category":..,"embedding":[..]}, ...]}
    // Every item is validated before any is stored; then all are stored in
    // one transaction (all or nothing).
    svr.Post("/bulk-insert", [&, dims](const httplib::Request &req, httplib::Response &res)
             {
        cors(res);
        Json body;
        if (!parseJsonBody(req, res, body))
            return;
        auto it = body.find("items");
        if (it == body.end() || !it->is_array() || it->empty() || (int)it->size() > kMaxBulkItems) {
            sendError(res, 400, err::InvalidArgument,
                      "need \"items\": an array of 1 to " + std::to_string(kMaxBulkItems) + " vectors");
            return;
        }

        std::vector<VectorDB::NewVector> items(it->size());
        for (size_t i = 0; i < it->size(); i++) {
            std::string why;
            if (!parseVectorItem((*it)[i], dims, items[i], why)) {
                sendError(res, 400, err::InvalidArgument,
                          "items[" + std::to_string(i) + "]: " + why + "; nothing was stored");
                return;
            }
        }

        std::vector<int> ids;
        if (!db.insertBatch(items, ids, getDistFn("cosine"))) {
            sendError(res, 500, err::StorageError,
                      "failed to persist vectors; none of the " + std::to_string(items.size()) +
                      " were stored");
            return;
        }
        sendJson(res, {{"ids", ids}, {"count", ids.size()}}); });

    // DELETE /delete/123
    svr.Delete(R"(/delete/(\d+))", [&](const httplib::Request &req, httplib::Response &res)
               {
        cors(res);
        int id;
        if (!parseIdParam(req, id, res))
            return;
        if (!db.contains(id)) {
            sendError(res, 404, err::NotFound, "vector " + std::to_string(id) + " not found");
            return;
        }
        if (!db.remove(id)) {
            sendError(res, 500, err::StorageError,
                      "failed to delete vector " + std::to_string(id) + " from storage");
            return;
        }
        sendJson(res, {{"ok", true}}); });

    // GET /items?offset=0&limit=100  (legacy: bare array, ordered by id;
    // without offset/limit returns everything; total in X-Total-Count)
    svr.Get("/items", [&](const httplib::Request &req, httplib::Response &res)
            {
        cors(res);
        Page page;
        if (!parsePage(req, res, page))
            return;
        auto all = db.all();
        size_t begin = std::min(all.size(), (size_t)page.offset);
        size_t end = page.limit ? std::min(all.size(), begin + (size_t)page.limit) : all.size();

        Json items = Json::array();
        for (size_t i = begin; i < end; i++) {
            const auto &v = all[i];
            items.push_back({{"id", v.id},
                             {"metadata", v.metadata},
                             {"category", v.category},
                             {"embedding", roundedArray(v.emb, 4)}});
        }
        res.set_header("X-Total-Count", std::to_string(all.size()));
        sendJson(res, items); });

    // GET /items/count
    svr.Get("/items/count", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        sendJson(res, {{"count", db.size()}}); });

    // GET /benchmark?v=..&k=5&metric=cosine
    svr.Get("/benchmark", [&, dims](const httplib::Request &req, httplib::Response &res)
            {
        cors(res);
        SearchQuery q;
        if (!parseSearchQuery(req, dims, q, res))
            return;
        auto b = db.benchmark(q.v, q.k, q.metric);
        sendJson(res, {{"bruteforceUs", b.bfUs},
                       {"kdtreeUs", b.kdUs},
                       {"hnswUs", b.hnswUs},
                       {"itemCount", b.n}}); });

    // GET /hnsw-info
    svr.Get("/hnsw-info", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        auto gi = db.hnswInfo();
        Json nodes = Json::array(), edges = Json::array();
        for (auto &n : gi.nodes)
            nodes.push_back({{"id", n.id}, {"metadata", n.metadata},
                             {"category", n.category}, {"maxLyr", n.maxLyr}});
        for (auto &e : gi.edges)
            edges.push_back({{"src", e.src}, {"dst", e.dst}, {"lyr", e.lyr}});
        sendJson(res, {{"topLayer", gi.topLayer},
                       {"nodeCount", gi.nodeCount},
                       {"nodesPerLayer", gi.nodesPerLayer},
                       {"edgesPerLayer", gi.edgesPerLayer},
                       {"nodes", nodes},
                       {"edges", edges}}); });
}
