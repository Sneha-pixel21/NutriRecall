# NutriRecall

Personal health tracking and AI-assisted analysis, built as an academic minor project to explore Streamlit, databases, semantic retrieval, language-model APIs and Docker.

NutriRecall stores dated wellness records, displays historical trends and provides experimental guidance selected from a curated public knowledge base. Personal figures are calculated by Python; general guidance is displayed with sources and qualifications. It is an educational prototype without clinical validation.

## Implemented features

- Daily weight, protein, sleep and workout logging in SQLite, with one record per date.
- History with separate editing controls, confirmed deletion and CSV export.
- Dark Streamlit interface with Week, Month, Year and All time dashboard browsing.
- Reporting ranges, logging coverage, recorded-day averages and charts. Recorded zeros count; unlogged dates remain unknown.
- Week Compare for two consecutive rolling seven-day periods. Empty periods do not produce improvement deltas.
- One assistant interface with recognized direct record summaries, source-based guidance and bounded session follow-ups.
- Expandable sources, exact evidence, source-review warnings and processing details.
- Local Docker packaging with persistent external volumes and a localhost-only published port.

Dashboard weeks are Monday–Sunday calendar weeks. Week Compare uses rolling seven-day periods. Assistant summaries use seven days ending on the date selected in the sidebar. These are distinct reporting windows. Current-period dashboard coverage counts elapsed days through today; monthly and yearly headline averages use recorded days directly. Year charts aggregate monthly; All time does so for spans longer than 366 days.

The displayed score weights protein, sleep and workout components as 40%/30%/30%, then maps the result to 1–10. The protein reference is weight × 1.6 and the sleep component uses eight hours. These are application heuristics, not medical assessments or individualized prescriptions.

## Screenshots

The following user-supplied captures use fictional demonstration records. They illustrate the interface and individual responses; they are not a complete acceptance evaluation. The demonstration records were constructed separately from historical test fixtures.

### November dashboard

![November dashboard reporting range, coverage and metrics](assets/screenshots/demo/dashboard_overview.png)

![November weight, protein and sleep charts](assets/screenshots/demo/dashboard_charts.png)

### Daily Log and History

![Daily Log input form](assets/screenshots/demo/daily_log.png)

![Fictional record history and editing controls](assets/screenshots/demo/history.png)

### Week Compare

![Rolling seven-day comparison](assets/screenshots/demo/week_compare.png)

### Direct record summary

![Code-rendered summary with six of seven days recorded](assets/screenshots/demo/direct_summary.png)

The displayed 4–10 November demonstration has six recorded days, a 102.5 g recorded-day protein average and approximately 7.1 hours of sleep. These values belong to the demonstration dataset, not every user's records.

### Guidance, sources and exact evidence

![Plant protein guidance with citations and qualifications](assets/screenshots/demo/food_answer.png)

<details>
<summary>Inspect the sources and exact evidence from this example</summary>

![Sources and review notes](assets/screenshots/demo/food_sources.png)

![Exact evidence](assets/screenshots/demo/food_evidence.png)

</details>

![Recorded sleep figures separated from general guidance](assets/screenshots/demo/mixed_answer.png)

The food example retains extra athlete/supplement context. The mixed sleep example lists all age ranges rather than directly applying the stated age and retains a generic age qualification. These captures should not be described as complete conversational acceptance.

## Architecture

```text
Daily form → validation → SQLite → Python calculations
                            ├→ Dashboard / History / Week Compare / CSV
                            └→ selected seven-day record summary

Question → request routing
  ├→ recognized record summary → code-rendered figures (zero LLM calls)
  ├→ explicitly confirmed help action → curated warning (zero LLM calls)
  └→ contextual reference resolution only when needed
       → CPU MiniLM embedding → Chroma public-knowledge retrieval
       → GPT-OSS-20B via Groq selects evidence
       → code validates source/item references and renders source content
       + requested personal figures calculated and displayed locally
```

The knowledge base contains **16 paraphrased passages**, four each for protein, sleep, activity and weight gain. Sources are NIH ODS, CDC, WHO and NHS. Each passage includes source name, URL, section, checked-on metadata, and population/limitation qualifications. The NHS passages preserve the overdue-review qualification recorded when checked; a stored check date does not imply a new medical review.

`sentence-transformers/all-MiniLM-L6-v2` produces **384-dimensional normalized embeddings on the CPU**. Chroma retrieves up to six candidates; the provisional cosine-distance cutoff is 0.60. Distance is not a probability of correctness. The application index is under `chroma_db/knowledge_minilm_v1`.

The model selects source IDs and passage or food-item indices. Code checks those references and renders source-derived text, food relationships and qualifications. **Valid references do not prove relevance, completeness or applicability.** Personal-log arithmetic is separate from public evidence.

| Request | Normal language-model calls |
|---|---|
| Tracking, charts, history and CSV | 0 |
| Recognized direct record summary | 0 |
| Standalone supported guidance | 1 evidence-selection call |
| Contextual follow-up requiring resolution | Up to 1 additional resolution call before selection |
| Explicitly confirmed curated warning | 0 |
| Optional evaluation review | 1 additional same-model review call |

Review is an explicit evaluation option, not the default or independent factual verification. Groq calls have a ten-second timeout setting per call and no automatic retries, repairs or provider switching. Unsupported requests can abstain without a selection call when no evidence or log context requires further processing; abstention and routing are not universally reliable.

Conversation context is limited to three completed turns and 6,000 characters. The default selection request includes the question, retrieved public evidence, eligible log-field names and bounded history; it does not receive fresh numerical log values. Previous session answers may contain earlier figures. Explicit evaluation review can receive a relevant fresh summary. New conversation clears context, and changing log sharing starts a new conversation.

The current app does not use the legacy TF-IDF and summary-memory helpers retained in `utils/ai.py` for compatibility. Permanent conversational memory and autonomous agents are not implemented.

## Run locally

Use Python 3.11 and run from the repository root. For example, with Conda:

```powershell
git clone https://github.com/Sneha-pixel21/NutriRecall.git
cd NutriRecall
conda create -n NTR python=3.11
conda activate NTR
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`. SQLite is created at `data/health_logs.db`; the legacy CSV is not the app's storage backend. An empty installation starts without demonstration or personal records.

For cloud guidance, open **AI settings & data sharing** and enter your own Groq API key. The configured model is **`openai/gpt-oss-20b`**. The app does not automatically load `.env`; notebook and evaluation helpers can use it. Keep keys private. Provider rate limits and availability apply.

First knowledge retrieval may download MiniLM and prepare its index. Tracking pages do not load the embedding model. After caching, embeddings run locally; Groq-backed guidance still requires network access.

Ollama is configurable and defaults to `phi3:mini`. Install the optional Python client with `python -m pip install ollama`, start Ollama separately and select an installed tag. Adapter/mock coverage exists; actual local Ollama model and GPU execution were not verified on the project machine.

To demonstrate direct summaries, enable log sharing and ask `Summarise my logged protein and sleep.` The supported wording is limited: an observed paraphrase containing `last seven days` fell through to the evidence-selection route. Inspect Review details instead of assuming every summary-like question uses zero model calls.

Under **Help & safety**, the user can explicitly select and confirm curated weight-loss warning guidance. This is requested information, not automatic symptom detection.

## Local Docker packaging

The image uses Python 3.11, CPU-only PyTorch and a non-root `appuser`. `.dockerignore` is a build allowlist: credentials, health records, databases, notebooks, evaluation outputs and report files are excluded. Compose publishes only `127.0.0.1:8501`.

| External volume | Container path | Contents |
|---|---|---|
| `nutrirecall-dev-data` | `/app/data` | SQLite records |
| `nutrirecall-dev-chroma` | `/app/chroma_db` | Public knowledge indexes |
| `nutrirecall-dev-models` | `/home/appuser/.cache/huggingface` | Model cache |

For a fresh installation, create the external volumes and start the service:

```powershell
docker volume create nutrirecall-dev-data
docker volume create nutrirecall-dev-chroma
docker volume create nutrirecall-dev-models
docker compose up --build -d
```

Existing volumes are reused and are separate from the Windows data folder. The runtime image contains no API key; enter one through the sidebar for cloud guidance. Local Docker packaging is completed; public deployment is planned as future work.

## Verification and limitations

The following distinguishes historical project evidence from the fresh offline repository check. No new live API or Docker evaluation was performed:

| Evidence | Recorded finding | What it establishes |
|---|---|---|
| Historical Windows offline suite | 168 tests passed | Code behavior under controlled/mocked conditions |
| Repository refresh offline rerun | 168 tests passed in 87.999 seconds after correcting a date-boundary test setup | Current offline regression result; not live answer acceptance |
| Updated user-run Docker suite | 168 tests passed in 17.640 seconds with networking disabled, no API keys and no persistent health-data volumes attached | Offline container behavior, not live answer quality |
| SQLite persistence and backup | Synthetic data survived container replacement; backup integrity returned `ok` | Specific storage checks |
| Real MiniLM/Chroma verification | 16 passages and 384-dimensional embeddings checked | Actual retrieval and metadata checks for the verification setup |
| Separate network-disabled reopen | Cached model and dedicated verification index reopened without rebuilding; IDs matched and distances matched within tolerance | Persistence of those public verification resources |
| Retrieval development cases | Expected passages recovered in 8/8 passage cases; an additional exercise paraphrase recovered only 1/2 expected passages | Small-case retrieval behavior, not universal grounding |
| Focused user-run live checks | Food, plant follow-up, medical boundary, activity uncertainty and unrelated-request behaviors inspected | Only the stated requests and criteria |

The real retrieval verification uses a **dedicated index**, distinct from the app index. `scripts/verify_retrieval.py` has seed and reopen phases. The network-disabled reopen compared source text/metadata, IDs and distances within 0.00001. Its four mocked safeguard tests are separate from that real integration check. The helper is excluded from the runtime image; verification needs a separate read-only mount.

Earlier provider-blocked acceptance cases remain blocked, and earlier failures or partial answers are not relabeled by later focused checks. A protein recheck remained partial; the later stage-note revision was followed by a specific successful sleep recheck, not a complete protein or acceptance-suite rerun. The screenshot examples above are separate demonstrations and preserve their remaining answer limitations.

The knowledge base and live coverage are small. Retrieval may miss useful passages or add irrelevant context. Answers can be repetitive, indirect or incomplete. Summary and follow-up routing have phrasing limits. Provider limits can interrupt evaluation. No clinical validation, systematic user study, load study or longitudinal effectiveness result is claimed.

The first repository-refresh run executed 168 tests and failed two Month/Year subtest assertions in one UI test. That test carried the current week's Monday into another view, which can belong to a previous month/year. Resetting to today before each view assertion corrected the test setup; the app navigation code was unchanged. The subsequent focused run passed 14 tests and the full rerun passed 168. Historical passing runs remain distinct from this sequence.

### Offline tests

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m unittest discover -s tests -v
```

Tests use synthetic records and mock storage/model resources where appropriate. They do not require a Groq key or establish live grounding quality. Optional evaluation scripts, `scripts/evaluate_rag.py` and `scripts/compare_rag.py`, make real provider requests only with `--live`; approve a specific call budget before running them and retain failures as well as successes. Same-model review is not independent factual verification. Local generated evaluation artifacts are not distributed as reproducible acceptance evidence.

## Project files

| Location | Role |
|---|---|
| `app.py` | Streamlit pages, session state, request routing and displays |
| `utils/db.py` | SQLite CRUD and CSV export |
| `utils/dashboard.py` | Calendar reporting periods, coverage and aggregation |
| `utils/ai.py` | Scores, record summaries and pipeline integration; legacy helpers retained |
| `utils/rag.py` | Passage loading, embeddings, Chroma retrieval and source display |
| `utils/evidence.py` | Indexed evidence units, selection validation and rendering |
| `utils/grounding.py` | Request handling, bounded context, provider adapters and response assembly |
| `knowledge_base/nutrition_v1.json` | Curated public passages and metadata |
| `tests/` and `scripts/` | Offline checks and opt-in evaluation/verification tools |
| `notebooks/` | Historical prototypes and development experiments; not required to run the app |
| `Dockerfile`, `compose.yaml`, `.dockerignore` | Local container packaging |

Never use `git add .` without reviewing changes. Ignore rules do not untrack existing files: the legacy tracked CSV and historical notebook outputs require a separate publication review. Keep personal records, credentials, generated indexes and private evaluation artifacts out of public commits. Only reviewed synthetic captures should appear in documentation.

## Future work

- Broaden repeated and paraphrased evaluations, retaining unsuccessful results.
- Improve retrieval relevance/completeness and reduce unnecessary context.
- Make answers more concise and improve contextual routing.
- Expand and maintain reviewed public knowledge and verify actual Ollama execution.
- Prepare public deployment with access controls, secure credentials, backups and operational validation.

Voice, agents, Postgres and permanent conversational memory are not implemented.

## Team

- **Archit Yadav:** group lead; RAG and scope improvements.
- **Sneha Kushwaha:** project owner.
- **Kabir Chauhan:** frontend.

## License

[MIT](LICENSE).
