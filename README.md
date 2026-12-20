# Kyro AI Service

FastAPI service for product search, recommendations and a multi-turn shopping
chatbot. Status reviewed: 2026-11-21 (after GĐ5). Measured on a 22-product
catalog with little real traffic; see the evaluation report for what the
numbers do and do not show.

- [Architecture](docs/ARCHITECTURE.md): components, data, strategies, chat pipeline
- [API contract](docs/API_CONTRACT.md): endpoints, auth, request/response fields
- [Evaluation report](docs/evaluation-report.md): search, chat, recsys, online metrics, load test
- [Documentation index](docs/README.md)

## Local setup

Python 3.11 is used by Docker/CI. PostgreSQL with pgvector is required for serving.
Redis and RabbitMQ support caching/events. Backend fields/APIs are unchanged.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Create your own `.env` from `.env.example`; do not overwrite an existing local
configuration or commit credentials. Set URLs for your environment.

Chat defaults to `LLM_PROVIDER=ollama` with `OLLAMA_MODEL=qwen3.5:4b`.
With Ollama running on the host, download the model once:

```powershell
ollama pull qwen3.5:4b
```

Set `OLLAMA_BASE_URL` for Python running directly on the host. For Docker Compose,
set `OLLAMA_BASE_URL_IN_DOCKER` in the Compose project's environment if Ollama
uses an address other than `http://host.docker.internal:11434`, and make sure
Ollama accepts connections from the AI container. Use `LLM_PROVIDER=none` for
the parser and reply templates. The `gemini` and `openrouter` providers require
explicit selection and their respective API key. With `LLM_PROVIDER=ollama`,
set `OLLAMA_GEMINI_FALLBACK=true` and provide `GEMINI_API_KEY` to allow chat
text and photos to go to Gemini on timeout or HTTP 408, 429, 503 or 504.
Ollama gets half the available request budget when this option is enabled.
The next turn starts with Ollama again. If both fail, chat uses its templates.

After reviewing and approving the target DB, apply migrations and start the API:

```powershell
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

The repository's default Docker Compose web startup invokes `alembic upgrade head`.
No generated catalog is seeded on startup. A fresh clone does NOT contain the
local 15-SKU DB snapshot; supply a catalog through guarded sync/event paths.
An unavailable DB is not silently replaced by generated JSON.
The existing D:\Kyro integration workspace instead has a local override that
starts Uvicorn without migrations/seeding and reuses its existing DB and `.env`.
Check that override before recreating the container; the default Compose file
alone is not equivalent to the local override.

With `AUTO_BOOTSTRAP_CATALOG=true`, the AI service checks prices against the catalog
at startup and every 15 minutes to catch changes made without a `product.updated` event.
It matches product ID, variant ID and SKU before changing prices. A different set of
variants requires a catalog lifecycle event or a full sync. Normal price changes
continue to arrive through RabbitMQ.

- Docs: `http://localhost:8000/docs`
- Liveness/readiness: `/api/v1/ai/live`, `/api/v1/ai/ready`
- Chat/SSE: `POST /api/v1/ai/chat`, `POST /api/v1/ai/chat/stream`
- Browser events (via gateway): `POST /api/v1/ai/interactions/view`, `POST /api/v1/ai/interactions/event` (CLICK, ADD_TO_CART)

The RabbitMQ consumer is a separate process: `python scripts/run_consumer.py`
(the `consumer` service in docker-compose). It must use the backend broker
(`kyro-rabbitmq`), which carries `product.*` and `order.created`. Set
`RUN_EVENT_CONSUMER_IN_API=true` only for a single-process local API; never
with multiple uvicorn workers. PURCHASE rows come from `order.created`.

Mutation/user-specific routes require trusted backend credentials. Do not expose
`INTERNAL_API_TOKEN` to browsers, trust browser user IDs or disable auth to
work around the incomplete signed-in identity bridge.

## Recommendation and support workflows

Similar/accessory/trending/personalized routes and Item-KNN remain. Serving and
offline evaluation share the user-item model. Encoding requires a verified
model revision. Chat ranks with the same signals as the recommendation API
(semantic vectors, profile, popularity) plus soft preferences.

Evaluation/training and ingestion dry-run are supporting workflows, not proof
of real-world quality. The legacy FP-Growth chain has been removed. Category suggestions
are not verified compatibility or purchase evidence. Do not treat the legacy
trainer as a verified-data training pipeline. `scripts/simulate_interactions.py` generates labelled synthetic sessions
(dry-run unless `--apply`; `--purge` removes them; rows are tagged
`context_data.source = synthetic_simulator` and reported as synthetic).
Embedding provenance integration and the Docker model-preload layer are unfinished.

## Multi-turn chatbot (chat v2)

`/chat` and `/chat/stream` keep a conversation (`conversation_id`, owner-checked,
7-day retention in `chat_conversations`/`chat_turns`). Each turn:

1. understand the message: deterministic parser (budget ranges, "tầm X củ",
   RAM/storage, brands and exclusions, "cái thứ N", compare / similar /
   accessories / question intents, soft preferences), optionally refined by an
   LLM whose numbers, brands and categories must be grounded in the message;
2. update slot state (`conditions` in the response are its chips);
3. call the recommendation tools: hard-condition eligibility (catalog + SKU),
   then ranking by semantic vectors, user profile, recent popularity and
   soft-preference matches, with brand diversification; or similar /
   accessories / compare / product facts;
4. stream product cards first, then check LLM prose sentence by sentence.
   The backend writes price quotes from the card's catalog entry and answers
   directly when the customer asks for a price. Follow-ups use the latest
   catalog price for the SKU shown in the previous recommendation. A
   deterministic answer is used when the LLM is unavailable.

Business rules (group B):

* "tầm X" is a target, not a cap: products up to X × 1.15 stay eligible and
  closeness to X ranks higher (chip `~ Xtr`); "dưới X" remains a hard cap.
* A named brand ("laptop Dell") is a preference ranked first (chip `Ưu tiên`);
  only "chỉ / phải là / chỉ lấy … / … thôi" makes it strict (chip `Chỉ`).
* "rẻ hơn cái N" caps below that item's price; plain "rẻ hơn" caps at 85 % of
  the average price of the cards just shown.
* Similar products prefer the ±30 % price band (`similar-sku-v2.3-*`).
* For 30 days after a purchase the bought category is damped (×0.3) and its
  accessories are promoted in personalised recommendations.

Lists are tracked as `chat_v2_hybrid`. Evaluate with
`python scripts/evaluate_chat.py` (parser only) or `--live` (spends LLM quota).

### Photo chat and Gemini diagnostics

Keep `LLM_PROVIDER=ollama` for local Qwen. On production, set
`LLM_PROVIDER=gemini`, `GEMINI_MODEL` and `GEMINI_API_KEY` in the AI service
environment. Gemini as the primary provider never switches to Ollama.

Chat model calls share `LLM_TOTAL_BUDGET_SECONDS` (default 12 seconds, capped
at 30) across interpretation, streaming and retries. Each provider request
also respects `LLM_REQUEST_TIMEOUT_SECONDS` (default 8). These limits cover
model processing. Uploads, database operations and gateway latency can add time.

To check Gemini vision, send an authenticated `POST /api/v1/ai/internal/gemini/check`
directly to the AI service with the `X-Internal-Token` header. The public
gateway blocks this route. The check sends a synthetic blank JPEG using the
chat schema, waits at most 12 seconds and can consume Gemini quota.
Run it on demand. The normal health probes do not contact Gemini.

| Response | Meaning |
| --- | --- |
| 200 | Gemini returned a valid structured response |
| 401 | Missing or invalid internal token |
| 409 | Another provider is selected |
| 503 | Missing configuration or provider failure. Check the sanitized detail and service logs |

Look for `operation=image`, `image_retry`, `interpretation`, `answer` or
`gemini_check` in the logs. Reasons include `http_400`, `http_403`, `http_429`,
`http_503`, `timeout`, `connection_error` and `invalid_response`.

## Semantic search and product vectors

`intfloat/multilingual-e5-small` (384 dims, pinned revision) encodes queries
with `query: ` and products with `passage: `. Product text
(`build_embedding_text`) holds name, type, brand, specs and a short
description; prices, ratings and sales are excluded. Every stored vector has
`embedding_metadata` (model, revision, text policy, content hash); unchanged
products are not re-encoded, catalog upserts refresh changed ones, and an
unconfigured encoder never wipes existing vectors. Products are never encoded
inside a request.

```powershell
python scripts/build_embeddings.py          # dry run
python scripts/build_embeddings.py --apply  # encode and store
python scripts/evaluate_search.py --k 5     # keyword vs vector vs hybrid on 50 labelled queries
```

## Baseline strategies (behaviour signals)

Computed from `user_interactions` (simulator rows excluded unless
`SERVING_INCLUDE_SYNTHETIC=true`); each falls back to catalog data when no
behaviour exists, and the strategy name in the response says which ran.

| Surface | Strategy | Signal |
| --- | --- | --- |
| trending | `interaction_trending_v1` | VIEW 1, CLICK 1.5, ADD_TO_CART 3, PURCHASE 5; 14-day window, 3-day half-life. Fallback `popular_best_seller_cold_start` |
| accessories | `co_purchase_then_category_v1` | products in the same order in at least 2 distinct orders, then declared complementary categories. Fallback `declared_category_complementary` |
| personalized | `profile_affinity_v1` | user's category (0.5) and brand (0.2) affinity over 90 days (14-day half-life) plus recent popularity (0.3); purchased items hidden. Fallback `cold_start_fallback_no_history` |
| all | rating prior | Bayesian shrinkage toward 3.0 with weight 5; unrated products rank at the prior |

Weights are fixed defaults, not tuned; compare strategies with the online report below.

### Nightly Item-KNN candidate training

Run `python -m scripts.check_item_knn_readiness` from the AI repository. The
job counts authenticated user-product pairs for active products since the most
recent training timestamp in the serving or candidate file. Without a model
file it checks the available history. The default mode logs JSON only.

The pilot defaults require 20 distinct user-product pairs, five users, and
three product pairs each seen by at least two users. With `--train-candidate
PATH`, the job trains only when all thresholds pass. The candidate file saves
the cutoff for the next run. The serving model is outside the candidate path.

For 00:05 Vietnam time, copy `scripts/check_item_knn_readiness.py` to
`~/item-knn/` on the VPS. Add the entry from
[`scripts/item-knn.crontab`](scripts/item-knn.crontab) using `crontab -e` for a
user with Docker access. Use `5 17` if cron runs in UTC or `5 0` if it runs in
Vietnam time. The job uses a one-off container from the existing AI image and
stores `candidate.json` and `retrain.log` under `~/item-knn/`. That directory is
mounted only for the job, so the running AI service does not load the candidate.

## Recommendation tracking (online metrics)

Every recommendation response (similar, accessories, trending, personalized,
chat cards) carries a per-request `recommendation_id` and `model_version`; the
ordered product list is logged in `recommendation_served` (migration
`20261121_0014`). The frontend echoes the id with `IMPRESSION` (card at least
half visible, once per list and product) and `CLICK` events on
`POST /api/v1/ai/interactions/event`. Cart adds and purchases are attributed to
the last recommendation click on the same product by the same actor within 7 days.

```powershell
python scripts/report_recommendation_metrics.py --days 30
```

Synthetic rows are excluded unless `--include-synthetic`. Counts are
descriptive; low traffic does not show that one strategy is better.

## Verification and remaining limits

```powershell
$env:LLM_PROVIDER = 'none'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check app scripts tests migrations tools
docker exec ai_service_app python scripts/build_evaluation_report.py   # offline evaluation summary
```

The default suite uses infrastructure and model doubles (no real LLM, DB or
broker), so it shows rule correctness, not live quality or latency.

Open limits (details in the evaluation report):

- Too little real traffic: 2 users qualify for offline recsys evaluation and
  online CTR is not yet meaningful; simulated-user results favour affinity
  models by construction.
- The search queries and chat dialogues were written for this catalog; no
  human rating of LLM prose yet.
- Catalog data issues for the backend team: one implausible laptop price,
  seven devices without RAM data, `order.delivered` without `userId`, and no
  cancellation event.
- Local Docker runs one uvicorn process (~130 req/s ceiling); production needs
  several workers and a separate consumer process.

Older inherited documents are in `docs/archive/` and are historical, not
current implementation claims.
