# Clustering-Based LLM Router

When a coding assistant gets a new request, which model should handle it? A cheaper model may be
enough for one task, while a more expensive model may be worth using for another. This project
recommends a model by finding similar coding tasks and looking at how each candidate performed on
them. You can adjust how much the router weighs price when making that recommendation.

The local demo takes a coding prompt and shows which model the router would pick, why it picked
that model, and when the recommendation changes as price matters more. The runtime returns a
recommendation. Calling the selected model is outside the runtime.

| If you want to… | Start here |
|---|---|
| Try a routing decision | [Run the demo](#run-the-demo), [UI guide](src/router/runtime/UI.md), or [runtime notebook](notebooks/runtime_demo.ipynb) |
| Understand a recommendation | [How the router works](#how-the-router-works) and [worked scoring example](docs/flows/scoring-formula.md) |
| Review what was measured | [Results and limitations](#results-and-limitations) and [overview deck](slides/router-overview/router-overview-slides.md) |
| Rebuild or calibrate | [Running the pipeline](#running-the-pipeline) and [CLI reference](docs/flows/cli-reference.md) |
| Find configs or data | [What is stored where](#what-is-stored-where) |

## Run the demo

You need Git, Python 3.11 or newer (the checkout targets 3.11), and
[uv](https://docs.astral.sh/uv/) 0.11.5 or newer. Allow internet access and disk space for the
dependencies and first download of the embedding model. The demo uses the checked-in artifacts
and runs on CPU without provider credentials, Docker, or a calibration run.

### Setup

```bash
git clone https://github.com/EmumbaOrg/clustering-based-llm-router.git
cd clustering-based-llm-router
uv sync
uv run router runtime ui
```

Open the URL printed after `router UI ready at`. The UI listens on localhost by default, and the
first start loads the encoder. If the port is busy, pass `--port <free-port>` and open the new
URL printed by the command.

### Follow one decision

1. Pick the Go HTTP handler example in the prompt menu and set λ to `0`. In the
   checked-in snapshot it lands in cluster 10, and `gpt-6.1-sol` has the lowest score.
2. Raise λ to `0.2`. The prompt stays in the same cluster, but the winner switches to
   `gpt-5.6-luna` as the price penalty grows.
3. Compare the cluster pass counts, predicted error, and price for each candidate. The chart
   shows where candidate scores cross. A small gap to the next-nearest cluster means a
   rewording could change the assignment.

![Router demo showing the prompt controls, selected model, and candidate score chart](slides/router-overview/img/router-ui.png)

The default UI shows four GPT candidates. The command-line `decide` command uses the full
configured runtime roster. Because the price scale is calculated across the active candidates,
the two views can produce different scores for the same prompt and λ. The
[UI guide](src/router/runtime/UI.md) has more example prompts and explains the output.

## How the router works

The offline pipeline learns which models did well on different kinds of coding tasks. The runtime
uses those measurements to score a new prompt. Both share the embedding, cluster assignment, and
artifact validation code in [`src/router/common/`](src/router/common/).

```mermaid
flowchart LR
    A["Coding benchmark tasks"] --> B["Embed and group with K-means"]
    B --> C["Cluster map"]
    B --> D["Grade candidate models on sampled tasks"]
    D --> E["Model error profiles"]
    F["New coding prompt"] --> G["Embed and find nearest cluster"]
    C --> G
    G --> H["Score candidates using error and price"]
    E --> H
    H --> I["Recommended model and score table"]
```

### Offline calibration

The pipeline collects prompts from five coding datasets, removes exact duplicates, and embeds
each prompt as 768 numbers with `jinaai/jina-embeddings-v2-base-code`. K-means groups those
vectors into clusters. The checked-in map has 24 clusters, each represented by its center vector,
or centroid.

Calibration samples gradeable tasks across the clusters, runs candidate models, and grades their
outputs with dataset tests. It records overall and per-cluster counts and error estimates. For
clusters with few graded tasks, calibration pulls the cluster estimate toward that model's
overall error rate. The [architecture flows](docs/flows/README.md) trace each stage.

### Runtime scoring

The runtime embeds the incoming prompt the same way and finds the nearest centroid. For each
candidate it looks up the cluster's smoothed error estimate. If the profile lacks cluster
coverage, it uses the model's overall error estimate and logs a warning if that model wins.

```text
score = predicted error + λ × normalized price
```

The lowest score wins. At λ = 0, only predicted error matters. Higher λ penalizes higher list
prices. The router sums each model's input and output list prices and scales the sums from 0 to 1
across the active candidate set. Ties break alphabetically by model ID. See the
[worked scoring example](docs/flows/scoring-formula.md) for the exact arithmetic.

### Runtime commands

```bash
uv run router runtime validate
uv run router runtime decide --prompt "Add a regression test for empty CSV input" --lambda 0.05 --json
```

`validate` checks the artifact pair and reports coverage gaps without loading the encoder.
`decide` returns the selected model, cluster and distances, every candidate's score, exclusions,
artifact IDs, timings, and a digest of the routing configuration. That digest identifies the
settings used for the decision. Each CLI invocation loads the encoder separately. The UI keeps
it loaded and caches prompt embeddings while the server is running. See the
[runtime validation rules](docs/flows/runtime-validation.md).

## Results and limitations

### Calibration snapshot

The [overview deck](slides/router-overview/router-overview-slides.md#results) summarizes the
four default UI candidates. The pass-rate denominator contains graded tasks. Excluded outcomes
are counted separately, including harness and dependency errors and grader timeouts. See the
[grading outcome definitions](docs/flows/outcomes.md).

| Model | Passed / graded | Pass rate | Excluded | Observed spend | Average turns |
|---|---:|---:|---:|---:|---:|
| `gpt-5.6-luna` | 163 / 228 | 71.5% | 12 | Unavailable | Unavailable |
| `gpt-6.1-sol` | 160 / 227 | 70.5% | 13 | $7.35 | 7.1 |
| `gpt-5.4-mini` | 132 / 221 | 59.7% | 19 | $14.73 | 14.6 |
| `gpt-5-nano` | 93 / 216 | 43.1% | 24 | Unavailable | Unavailable |

Among the 220 tasks with graded outcomes for both `sol` and `mini`, the deck reports 29 tasks
only `sol` passed and 6 only `mini` passed. Although `mini` had lower list prices, it used more
turns and output tokens and cost about twice as much over the 240-task run. The runtime still
uses list price as its cost input.

### What happens as λ increases

In the deck's four-candidate sweep, `sol` wins 7 of 24 clusters at λ = 0 and 3 at λ = 0.10.
At λ = 0.20, `luna` wins all 24. These counts show how the rule changes its recommendations
for the checked-in profiles. See the [λ sweep](slides/router-overview/router-overview-slides.md#who-the-router-picks-as-λ-grows).

### How to interpret the results

- **In-sample comparison.** The deck reports 76% for routing at λ = 0 and about 72% for always
  selecting `gpt-6.1-sol` in its in-sample comparison. The project has no held-out estimate of
  the routing gain. The 70.5% in the table is `sol`'s overall graded calibration rate.
- **Small, coding-focused samples.** The UI comparison typically has 7–10 graded tasks per
  cluster. Small score gaps carry substantial uncertainty, and the benchmark mix limits what
  the estimates can tell us about unfamiliar prompts or production traffic.
- **Task overlap.** `sol` and `mini` used the same 240-task selection. The earlier `luna` and
  `nano` runs used the same selection settings, but their task list is unavailable, so exact
  overlap with the later runs is unverified. See the [UI guide caveats](src/router/runtime/UI.md#caveats).
- **Available evidence.** [Model profiles](artifacts/model-profiles.json) contain aggregate
  counts and error rates. The checked-in [per-task CSV](artifacts/calibration-details-2026-09-18-171643.csv)
  covers the Gemma run. [Saved solution diffs](artifacts/solutions/) cover some `sol` and `mini`
  tasks. The checkout has no complete task-by-task GPT logs.
- **Runtime scope.** The project exposes a CLI and a local UI for individual routing decisions.
  Agent integration, session state, escalation, and budget enforcement are outside the current runtime.

## Running the pipeline

### What you need for a rebuild

| Workflow | Additional requirements |
|---|---|
| Build the corpus and clusters | Dataset downloads and disk space. The full corpus needs about 4 GB of one-time downloads, mostly Multi-SWE-RL. Hugging Face caches them under `~/.cache/huggingface/hub`. The project pins CPU-only PyTorch. A GPU is optional and needs a compatible PyTorch install. |
| Validate graders | Docker for SWE-smith, SWE-Gym, and the supported Multi-SWE-RL languages. BigCodeBench and DS-1000 use self-contained graders. |
| Calibrate with real models | The grader requirements plus Node.js 22.19 or newer, npm, the Pi coding agent, and configured provider credentials. Repository-backed tasks also need outbound GitHub access. See [Pi setup](#aligning-configmodelsyaml-with-the-pi-coding-agent). |

Docker-based grading can consume tens of gigabytes and substantial wall-clock time. The
Docker grader keeps the 15 most recently used images. SWE-smith images measured about
3.2–3.5 GB each. Examples from SWE-Gym ranged from about 2.9 GB for moto to 6.5 GB for pandas.
Larger tasks can take several minutes per grading call, especially when an image must be
downloaded or a build step reruns.

### Build the cluster map

Run [setup](#setup) first. The sampled run caps each data source for a cheaper check. It biases the
Multi-SWE-RL sample toward smaller repositories. Both build examples write to the default artifact
paths, so use a separate checkout if you want to keep the shipped demo artifacts available.
A rebuilt cluster map needs matching model profiles before the runtime will load the pair.

```bash
# Sample up to 200 rows per source before deduplication.
uv run router pipeline corpus --sample 200
uv run router pipeline embed
uv run router pipeline build-artifact

# Full run, about 29,300 rows before deduplication.
uv run router pipeline corpus
uv run router pipeline embed
uv run router pipeline build-artifact --k 24

# Or all three steps in one shot
uv run router pipeline run-all --k 24
```

The sampled run exercises every loader and gives you a CPU throughput estimate before a full
embedding pass. `embed --per-source-sample N` gives a source-balanced embedding sample. After
building the map, `visualize-clusters` plots a 2D PCA projection of tasks and their centroids.

### Validate graders and calibrate

Once `artifacts/cluster-map.json` exists, grade the reference and empty solutions first.
Review the printed results for each enabled source before starting a paid run.

```bash
uv run router pipeline validate-graders
```

When the reference solutions pass near 100% and empty solutions pass near 0% for each source,
run calibration with configured model access. A full run sends each selected task to each
configured model and writes a fresh `model-profiles.json`.

```bash
uv run router pipeline calibrate
uv run router runtime validate
```

To calibrate one model, pass `--tasks-file <pin>` and `--model <id>` to `calibrate`. This grades
the model on the exact pinned selection and merges its profile into the existing file.
`select-verified-tasks --target N` creates a pin by grading the reference and empty solutions
up front. See the [CLI reference](docs/flows/cli-reference.md) and
[long-running calibration guide](docs/flows/running-calibration.md).

### Aligning `config/models.yaml` with the Pi coding agent

Install the CLI with `npm install -g @earendil-works/pi-coding-agent`.

Calibration invokes the [Pi coding agent](https://www.npmjs.com/package/@earendil-works/pi-coding-agent)
once per task for each `runner: pi` candidate. Pi resolves the `provider` and `model_id` from
[`config/models.yaml`](config/models.yaml). Authenticate built-in providers through Pi. For a
custom provider, define the matching provider and model in `~/.pi/agent/models.json` or in
`$PI_CODING_AGENT_DIR/models.json` if you set a custom configuration directory. Keep credentials
in Pi's local authentication setup and use the settings for the model and provider you intend to run.

| `config/models.yaml` | Pi provider config | Note |
|---|---|---|
| `provider` | `providers.<name>` key for custom providers | Must match the provider name Pi recognizes. |
| `model_id` | `providers.<name>.models[].id` for custom models | Must match the model ID Pi recognizes. |
| `context_window` | `models[].contextWindow` | Informational on both sides; neither enforces it against the other. |
| `max_tokens` | `models[].maxTokens` | Keep this in line with what a real completion for these prompts actually needs. |
| `cost_input` / `cost_output` | `models[].cost.input` / `.output` | **Different units** — `config/models.yaml` is $ per 1k tokens, Pi's config is $ per 1M tokens; multiply by 1000 going from ours to theirs. |

`reference`/`null`-runner candidates (the grader-validation controls) never go through this path
at all — they're synthesized directly in `calibrate.py`, not run through `pi`.

## What the pipeline does

1. **`corpus`** — loads five benchmark/training datasets from Hugging Face, tags and dedups them into one corpus:

   | Source | Rows used | License |
   |---|---|---|
   | SWE-smith | 20,000 sampled (of ~59,136 available) | MIT |
   | SWE-Gym | 2,438 (all) | MIT |
   | BigCodeBench-Instruct | 1,140 (all, `v0.1.4` split) | Apache-2.0 |
   | DS-1000 | 1,000 (all) | CC-BY-SA-4.0 |
   | Multi-SWE-RL | ~4,723 (all of batch `data_20240601_20250331`) | unverified — see below |

   **Multi-SWE-RL is gradeable, but only partially** — `grading/multiswerl.py` grades its Go, JS,
   TS, Java, and Rust slices (Docker-based, same `dockerexec.py` sentinel protocol as swe-smith/
   swe-gym), and `config/calibration.yaml`'s `gradeable_sources` lists it alongside them. Only its
   C and C++ rows are corpus-only — not gradeable yet (not a hard technical limit, just not
   implemented) — so they're filtered out in `tasks.py`'s loader before ever becoming a gradeable
   task. It also can't use the generic `load_dataset(hf_id, split=split)`
   path the other four sources share: its batch-1 files have per-repo-heterogeneous nested fields, and Arrow schema
   unification across them fails outright (`TypeError: Couldn't cast array of type string to
   null`) — the same reason the HF dataset viewer is broken for this dataset. `corpus.py` instead
   fetches each file individually via `huggingface_hub.hf_hub_download` and parses it with plain
   `json.loads`. The dataset has no `problem_statement` field; its `title`/`body` is the *pull
   request* (a solution description), so the corpus text comes from `resolved_issues[].title`+
   `.body` instead (the *issue*, i.e. the actual problem) — measured 750 median chars vs. 128 for
   the PR text, present in every record sampled. Only the initial release batch is pulled (a
   second, larger upstream batch is deliberately not); even so, that's ~4GB (JSONL is
   row-oriented, so the ~750 chars of usable text per record can't be separated from the multi-MB
   test-log fields stored alongside it). **License is recorded as `unverified`** rather than
   resolved one way or the other: the dataset card states "licensed under CC0 ... subject to any
   intellectual property rights in the dataset owned by Bytedance" and that use "must comply with
   [the underlying repositories'] respective licenses", while the repo's own HuggingFace metadata
   tag says `license: other` — get sign-off from whoever owns data licensing before using this
   corpus beyond local experimentation.

   **SWE-Gym is gradeable too, the same way swe-smith is.** An earlier assumption — that grading it
   would require hand-resolving 161 distinct `version` strings against SWE-bench's own
   environment-setup constants, since rows carry no `environment_setup_commit` — turned out to be
   wrong once checked directly: prebuilt per-instance Docker images already exist and are public
   (Docker Hub, `xingyaoww/sweb.eval.x86_64.*`), and no repo-specific install step is needed at
   grade time (verified against `getmoto/moto` and, more demandingly, `pandas-dev/pandas`, whose
   editable install rebuilds automatically on next import when its build config changes). See
   `grading/swegym.py`'s module docstring for the full verification.

2. **`embed`** — embeds the corpus in-process with `sentence-transformers`
   (`jinaai/jina-embeddings-v2-base-code`, 768-dim, CPU) per the rule declared in
   `config/embedding.yaml`. No server, no HTTP call.

3. **`build-artifact`** — runs K-means at `config/clustering.yaml`'s `default_k` (override with
   `--k`), prints diagnostics (inertia, cluster-size spread), assembles `cluster-map.json`,
   validates it against the schema, and writes it to `artifacts/`.

4. **`validate-graders`** — GATE, run before trusting anything downstream. Runs each gradeable
   source's reference (gold) and empty (null) solutions through its grader without a model call.
   A reference failure, a null pass, or an infrastructure error warrants investigation before
   calibration. The command uses a seeded random sample per source. Repeat `--source` to narrow
   the run to specific datasets.

5. **`calibrate`** — selects tasks stratified across `cluster-map.json`'s clusters (from
   `config/calibration.yaml`'s gradeable sources), runs every model in `config/models.yaml`
   (including the `reference`/`null` controls) against them, and writes the smoothed per-cluster
   error rates to `model-profiles.json`.

**swe-smith, swe-gym, and multi-swe-rl tasks give the `pi` agent real repo access, not just a
paragraph.** `repo_context.py` clones the task's real repo (swe-smith's GitHub mirror at `HEAD`,
swe-gym's own upstream repo at `base_commit`, or multi-swe-rl's own upstream repo) and checks out
a disposable `git worktree` for each `run_pi`
call, so the agent's already-enabled read/bash/edit/write tools have a real, isolated working tree
to explore and fix rather than nothing to point them at. The resulting solution is captured via
`git diff` on that worktree — a tool-using agent's actual edits, not a hand-written diff parsed
from its text response — falling back to the old text-extraction path only if the agent responds
with prose instead of using its tools. A clone/checkout failure is recorded as `error_harness`
(never scored as a wrong answer) before `pi` is even invoked.
bigcodebench/ds1000 are unaffected — they're self-contained snippet tasks with no repo to clone.

**Calibration's target is pipeline completeness, not research-grade numbers.** The tiny task
volume this pass runs at (`tasks_per_cluster` in `config/calibration.yaml`) is chosen to exercise
the full pipeline cheaply, not to produce statistically confident error rates — see
`config/calibration.yaml`'s comments and `runner.py`'s docstring for the `reference`/`null`/`pi`
backend split that lets the grader itself be proven correct independent of any model's actual
coding ability.

## What is stored where

| Data | Location | What it is used for |
|---|---|---|
| Cluster centers and embedding settings | [`artifacts/cluster-map.json`](artifacts/cluster-map.json) | Assigns a prompt to one of the 24 shipped clusters. |
| Overall and per-cluster model statistics | [`artifacts/model-profiles.json`](artifacts/model-profiles.json) | Supplies counts and smoothed error rates for scoring. |
| Corpus task assignments | [`artifacts/task-cluster-map.json`](artifacts/task-cluster-map.json) | Connects calibration tasks to clusters and provides the source mix shown in the UI. |
| Ground-truth checks | [`artifacts/ground-truth-registry.json`](artifacts/ground-truth-registry.json) | Caches reference and empty-solution checks for task selection. |
| Calibration records | [`artifacts/`](artifacts/) | Contains a pinned task list, the Gemma per-task CSV, and selected solution diffs. |
| Downloaded dependencies and generated intermediates | Environment and caches | `uv` installs dependencies into `.venv/`. The pipeline writes `corpus.jsonl` and `embeddings.npz` to `.cache/`. Hugging Face uses its own cache for downloaded models and datasets. |
| Provider credentials | Pi's local configuration | Used for paid calibration. The demo uses the checked-in profiles. |

Git tracks the artifact paths explicitly allowed by [`.gitignore`](.gitignore).
`artifacts/archive/` holds local superseded runs when present.

### Configuration and compatibility

| Configuration | What it controls |
|---|---|
| [`config/embedding.yaml`](config/embedding.yaml) | Encoder, vector dimensions, L2 normalization, Euclidean distance, and prompt preprocessing. The build records the settings in the cluster map for the runtime. |
| [`config/clustering.yaml`](config/clustering.yaml) | Default cluster count, random seed, and K-means restarts. |
| [`config/calibration.yaml`](config/calibration.yaml) | Gradeable sources, tasks per cluster, source mix, timeouts, and smoothing weight. |
| [`config/models.yaml`](config/models.yaml) | Model roster, runner, provider, prices, and model settings. |

The runtime requires the profiles' `cluster_map_id` to match the map's `artifact_id` and
requires a profile for each active candidate. Changing list prices changes scoring immediately.
Adding a candidate requires a profile. Rebuilding the cluster map requires profiles calibrated for
that map.

The [artifact schemas](artifacts-schema/) check the shape of the JSON. Additional validation
checks centroid dimensions and finite values, zero-based cluster IDs, embedding compatibility,
and consistent task totals. See the [configuration map](docs/flows/config-map.md) and
[runtime validation rules](docs/flows/runtime-validation.md).

## Logging and troubleshooting

Pipeline commands log to stderr at `INFO` by default. Use `--log-level DEBUG` for more detail
and `--log-file` to append logs to disk. Calibration debug logs can include expected and
generated solutions.

```bash
uv run router pipeline --log-level DEBUG --log-file calibrate.log calibrate
```

| What you see | What to check |
|---|---|
| UI port is already in use | Pass `--port <free-port>` and open the URL printed at startup. |
| Runtime rejects the artifacts | Run `uv run router runtime validate` and check that the map and profiles belong to the same calibration setup. |
| Runtime reports a coverage gap | The candidate's overall error rate will be used for that cluster. |
| Grading excludes tasks | Check source dependencies, Docker availability for repository-backed graders, timeouts, and the printed outcome counts. |

## Project layout

```
src/router/
  cli.py             # top-level `router` command: mounts pipeline/ and runtime/ as subcommands
  common/            # shared by pipeline AND runtime — nothing here is stage- or mode-specific
    config.py          # loads config/*.yaml
    assign.py          # nearest-centroid assignment
    scoring.py          # predicted_error + lambda*normalised_cost -> selected model
    embedding.py        # text preprocessing + sentence-transformers encoding (batch or single-query)
    artifacts.py        # shared JSON Schema validation + write helpers for pipeline output
    logging_config.py   # logging setup
  pipeline/          # offline corpus, embedding, clustering, and calibration
    cli.py              # the `router pipeline` command group
    corpus.py           # dataset loading: tagging, exact dedup
    visualize.py        # 2D PCA cluster-visualization plot
    clustering/           # K-means + cluster-map.json assembly
    calibration/           # task selection -> grade -> smoothed rates -> model-profiles.json
      grading/               # one grader per data source
  runtime/           # prompt routing and the local web demo
    cli.py              # runtime commands: validate, decide, ui
    context.py           # loads + hard-validates both artifacts -> RoutingContext
    decide.py            # builds the routing decision and score table
    ui.py, ui.html       # local demo server and page
config/              # human-edited YAML: embedding/clustering/calibration/model-roster config
artifacts-schema/    # versioned JSON Schema for cluster-map.json / model-profiles.json
artifacts/           # shipped runtime artifacts and selected calibration records
tests/               # common, pipeline, calibration, and runtime tests
docs/flows/          # architecture, configuration, scoring, and CLI reference
tutorials/           # dataset and grader walkthroughs
notebooks/           # runtime decision examples
slides/              # overview deck and figures
```

## Tests

```bash
uv run pytest
```

All tests are pure — no network, no model downloads, no Docker, no `pi`/`llama` subprocess calls.
They cover preprocessing, dedup, K-means determinism/dtype, artifact assembly + schema validation
(including the cross-field invariants the schema itself can't express — see "Config and artifact
schema" above), nearest-centroid assignment, the smoothing/scoring arithmetic,
grading outcome classification, the logging setup, and the runtime's hard-fail validation +
lambda-sweep scoring against the `tests/runtime/fixtures/` artifact pair. Docker-based grading
(`grading/dockerexec.py`'s sentinel classification, `grading/swesmith.py`'s script construction) is
tested by monkeypatching `subprocess.run` — real `docker run` calls are exercised only by
`validate-graders`, not `pytest`. `test_registration.py` guards against a source being listed in
`gradeable_sources` but missing from one of the dispatch tables a real run depends on. The
`validate-graders` gate above is the actual correctness proof for grading — it needs real datasets
(and, for swe-smith, a reachable Docker daemon) and isn't part of `pytest`.
