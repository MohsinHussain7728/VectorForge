#include "demo_routes.h"

#include "json_utils.h"
#include "distance_utils.h"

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

        std::string meta, cat;
        std::vector<float> emb;
        if (getString(body, "metadata", meta) != FieldStatus::Ok || meta.empty()) {
            sendError(res, 400, err::InvalidArgument, "\"metadata\" must be a non-empty string");
            return;
        }
        if (getString(body, "category", cat) == FieldStatus::Invalid) {
            sendError(res, 400, err::InvalidArgument, "\"category\" must be a string");
            return;
        }
        if (getFloatArray(body, "embedding", emb) != FieldStatus::Ok) {
            sendError(res, 400, err::InvalidArgument,
                      "\"embedding\" must be an array of " + std::to_string(dims) + " finite numbers");
            return;
        }
        if ((int)emb.size() != dims) {
            sendError(res, 400, err::InvalidArgument,
                      "need " + std::to_string(dims) + "D embedding, got " + std::to_string(emb.size()) + "D");
            return;
        }

        int id = db.insert(meta, cat, emb, getDistFn("cosine"));
        if (id < 0) {
            sendError(res, 500, err::StorageError, "failed to persist vector");
            return;
        }
        sendJson(res, {{"id", id}}); });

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

    // GET /items  (legacy: bare array)
    svr.Get("/items", [&](const httplib::Request &, httplib::Response &res)
            {
        cors(res);
        Json items = Json::array();
        for (auto &v : db.all())
            items.push_back({{"id", v.id},
                             {"metadata", v.metadata},
                             {"category", v.category},
                             {"embedding", roundedArray(v.emb, 4)}});
        sendJson(res, items); });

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
