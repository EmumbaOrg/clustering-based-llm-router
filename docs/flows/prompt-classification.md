# How prompts are classified

The router puts each incoming coding prompt into one of 24 groups of similar tasks. It then uses
each candidate model's measured error rate for that group to choose a model. This note covers only
the grouping step: how the groups are built and how a new prompt is assigned to one.

The groups are **clusters** found by k-means over prompt embeddings, with no labels involved. A
prompt's class is the id (0–23) of the nearest cluster centroid.

```mermaid
flowchart LR
    subgraph Offline["Offline, run once"]
        A["~28.7k coding-task prompts<br/>from 5 public datasets"] --> B["prepare_embedding_input<br/>+ embed_texts"]
        B --> C["run_kmeans, k = 24"]
        C --> D["cluster-map.json<br/>24 centroids + embedding settings"]
        C --> T["task-cluster-map.json<br/>cluster id per corpus task"]
    end
    subgraph Runtime["Per prompt"]
        P["New prompt"] --> E["embed_one"]
        E --> F["assign_cluster"]
        D --> F
        F --> G["cluster id + runner-up"]
    end
```

| Step | Function | File |
|---|---|---|
| Preprocess text | `prepare_embedding_input` | [`src/router/common/embedding.py`](../../src/router/common/embedding.py) |
| Embed a batch / one prompt | `embed_texts` / `embed_one` | [`src/router/common/embedding.py`](../../src/router/common/embedding.py) |
| Fit clusters | `run_kmeans` | [`src/router/pipeline/clustering/cluster.py`](../../src/router/pipeline/clustering/cluster.py) |
| Write the centroid artifact | `build_cluster_map_dict` | [`src/router/pipeline/clustering/cluster_map.py`](../../src/router/pipeline/clustering/cluster_map.py) |
| Load centroids | `load_cluster_map` | [`src/router/common/assign.py`](../../src/router/common/assign.py) |
| Classify a vector | `assign_cluster` | [`src/router/common/assign.py`](../../src/router/common/assign.py) |
| Add a new source to existing clusters | `assign_incremental_clusters` | [`src/router/pipeline/clustering/incremental.py`](../../src/router/pipeline/clustering/incremental.py) |

Settings live in [`config/embedding.yaml`](../../config/embedding.yaml) and
[`config/clustering.yaml`](../../config/clustering.yaml).

## 1. Preprocessing and embedding

`prepare_embedding_input(text, max_chars)` converts CRLF to LF, trims leading and trailing
whitespace, and keeps the first 8,000 characters (about 2k tokens). It does no lowercasing and no
whitespace collapsing, because case and indentation carry meaning in code.

`embed_texts` then encodes the text with `sentence-transformers`, locally on CPU:

```python
model = SentenceTransformer("jinaai/jina-embeddings-v2-base-code", trust_remote_code=True)
vectors = model.encode(prepared, batch_size=4, normalize_embeddings=True, convert_to_numpy=True)
return vectors.astype(np.float64)   # shape (n, 768)
```

- `trust_remote_code=True` is needed because the Jina v2 models ship their own model code.
- `normalize_embeddings=True` L2-normalises each vector, so Euclidean distance ranks prompts the
  same way cosine similarity would.
- The output dimension is checked against the configured 768, and an error is raised on mismatch.
- The encoder is loaded once per process and cached (`functools.lru_cache`).

`embed_one(text, config)` is `embed_texts([text], config)[0]`, so offline and runtime share one
encoding path.

## 2. Building the clusters (offline)

**Corpus.** The corpus is the problem-statement text of 28,688 tasks after exact deduplication
(SHA-256 of the trimmed text, first occurrence kept). Only issue and prompt text is used, never
patches or repository code.

| Source | Prompts | Text field | Kind of task |
|---|---:|---|---|
| SWE-smith | 19,998 (capped from ~59k) | `problem_statement` | Python repository bug fixes (synthetic bugs in real repositories) |
| Multi-SWE-RL | 4,328 | `resolved_issues[].title + body` | Real bug fixes in Go, JS/TS, Java, Rust, C/C++ |
| SWE-Gym | 2,227 | `problem_statement` | Real Python repository bug fixes |
| BigCodeBench | 1,139 | `instruct_prompt` | Standalone function-writing tasks |
| DS-1000 | 996 | `prompt` | Standalone data-science tasks (pandas, NumPy, …) |

**Clustering.** `run_kmeans` fits scikit-learn k-means:

```python
model = KMeans(n_clusters=24, n_init=10, random_state=42)   # k-means++ init, best of 10 runs
labels = model.fit_predict(vectors)                         # cluster id per corpus prompt
centroids = model.cluster_centers_.astype(np.float64)       # shape (24, 768)
```

`n_init` is set explicitly because scikit-learn's `"auto"` resolves to a single run. Cluster
sizes range from 737 to 1,694 prompts. The `labels` become
[`artifacts/task-cluster-map.json`](../../artifacts/task-cluster-map.json) (`task_id`, `source`,
`cluster_id` for every corpus task).

**Artifact.** [`artifacts/cluster-map.json`](../../artifacts/cluster-map.json) holds everything
needed to classify a prompt:

```json
{
  "artifact_id": "clustermap-2026-09-01-k24-s42",
  "embedding": {
    "model_id": "jinaai/jina-embeddings-v2-base-code",
    "dimensions": 768, "normalisation": "l2", "distance": "euclidean", "centroid_dtype": "float64",
    "input": { "normalisation": "crlf-lf+trim", "truncation": { "unit": "chars", "max": 8000, "strategy": "head" } }
  },
  "kmeans": { "k": 24, "seed": 42, "n_init": 10, "corpus_size": 28688, "corpus_digest": "sha256:…", "sources": [ … ] },
  "clusters": [ { "id": 0, "size": 1234, "centroid": [ 768 floats ] }, … ]
}
```

The runtime reads its embedding settings from this file, not from local config, so a prompt is
always embedded exactly as the corpus was. The runtime refuses to start if the configured encoder
differs from the one recorded in the map. Loading rejects duplicate cluster ids or ids outside
0…k−1, and `assign_cluster` raises if a vector's dimension doesn't match the centroids.

## 3. Classifying a new prompt

`assign_cluster(vector, cluster_map)` scans the centroids once in id order:

```python
for cluster_id in range(k):
    diff = vector - centroids[cluster_id]
    dist = float(np.dot(diff, diff))            # squared Euclidean distance
    if dist < best_dist:                        # strict "<": a tie keeps the lower id
        runner_up_id, runner_up_dist = best_id, best_dist
        best_id, best_dist = cluster_id, dist
    elif dist < runner_up_dist:
        runner_up_id, runner_up_dist = cluster_id, dist
```

It returns a `ClusterAssignment(cluster_id, distance, runner_up_cluster_id, runner_up_distance)`.
The result is deterministic. The runner-up shows how close the prompt is to a boundary.

End to end:

```python
from router.common.assign import assign_cluster
from router.common.embedding import embed_one
from router.runtime.context import load_routing_context

ctx = load_routing_context(Path("artifacts/cluster-map.json"), Path("artifacts/model-profiles.json"), 0.0)
vector = embed_one(prompt, ctx.embedding)        # embedding settings taken from cluster-map.json
assignment = assign_cluster(vector, ctx.cluster_map)
```

Assignment takes under a millisecond. Embedding dominates: about 0.1–0.2 s per prompt once the
model is loaded, and the first load takes tens of seconds.

### Examples (checked-in artifacts)

| Prompt | Cluster | Distance | Runner-up (distance) | What the cluster mostly contains |
|---|---:|---:|---|---|
| "Fix the Go HTTP handler so that a context cancellation from the client stops the downstream gRPC call instead of leaking the goroutine. Add a test using httptest." | 10 | 0.792 | 18 (0.888) | SWE-smith 84%, Multi-SWE-RL 12% |
| "Write a function that takes a pandas DataFrame and returns the rolling 7-day mean of the 'sales' column, grouped by 'store'." | 6 | 0.892 | 7 (1.045) | DS-1000 60%, SWE-smith 21% |

## 4. Adding data without re-clustering

A new prompt source is embedded into its own file and passed through `assign_cluster` against the
**existing** centroids. The map is not refit, because refitting would renumber the clusters and
invalidate every per-cluster measurement. `assign_incremental_clusters` skips task ids already in
`task-cluster-map.json`, and with `apply=True` backs the file up before appending the new
assignments. SWE-bench Pro's 642 prompts were added this way and landed in 23 of the 24 clusters.
