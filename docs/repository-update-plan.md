# Repository update review

The remote main branch points to 1e1323f. The remote feat/rag-improvements branch points to 7d4824c and matches local HEAD at review time. The latest implementation is already pushed to that feature branch; main has not incorporated it. No fetch, checkout, commit, push or merge was performed in this review.

## Publish as a coherent change

Review the existing feature branch against main rather than copying only README.md. Its 32-file committed difference includes the Streamlit app, ai/db integration, new dashboard/rag/evidence/grounding modules, the 16-passage knowledge base, theme, requirements, tests, evaluation scripts and Docker packaging. The reviewed branch name/hash describes Git status, not a deployment.

Additional local work prepared in this review:

- Refreshed README.md to reflect GPT-OSS-20B through Groq, CPU MiniLM/Chroma, source selection/rendering, session bounds, model-call counts, missing-day handling, verification scope and planned deployment.
- Added ten previously approved synthetic screenshots under assets/screenshots/demo/; removed obsolete screenshot placeholders and the old demo embed from the README without deleting historical assets.
- Documented the observed direct-summary paraphrase routing limit and remaining food/sleep presentation issues.
- Corrected the existing UI test setup to reset the anchor before each calendar mode, making its future-navigation assertions valid at month/year boundaries.

## Review before a commit or pull request

- data/health_logs.csv is still tracked even though data/ is ignored. Do not stage its local modification. Removing that path from the index while preserving the local file needs a deliberate Git change; it has not been done here. Review existing public history separately if any published records were personal.
- notebooks/NeutriRecall.ipynb has a pre-existing local modification. It was not changed or staged here. Inspect notebook outputs for records, credentials, account identifiers and obsolete results before any future publication. Retain historical failures accurately if sanitizing outputs.
- Historical assets/demo and assets/screenshots files remain tracked. The new README uses the approved synthetic captures; older media should be reviewed separately before retaining it as public project documentation.
- Credentials, data, generated indexes, evaluations and the report stay outside the proposed documentation change. A limited tracked-text credential-pattern scan found no matches; this is not a full history or image audit.
- Requirements currently specify minimum versions rather than a lock file. A reproducibility/locking update should follow an isolated compatibility run; do not claim arbitrary future dependency versions were verified.

## Completion path

1. Review the prepared README and synthetic screenshots.
2. Resolve tracked-data and notebook/media publication decisions without overwriting local records.
3. Review the offline results below; model calls and Docker commands require separate approval.
4. With user approval, stage only reviewed paths, commit on the feature branch, and push it.
5. Open a pull request from feat/rag-improvements to main with both implementation and documentation scope; review checks before merging.

No new feature implementation is necessary merely to bring main up to the demonstrated project version. Additional routing, retrieval or brevity fixes should be evaluated as separate changes. A future CI workflow is useful but has not been added or claimed as passing.

## Offline regression discovered during this review

The first fresh run executed 168 tests in 116.967 seconds and failed two subtest assertions in `test_dashboard_future_navigation_limits` (Month and Year). The test returned to the current week's Monday before switching modes; at a month/year boundary that anchor belongs to the prior month/year, so Next is correctly enabled. The test now resets to today before each independent view-mode assertion. Application navigation code was not changed. The original failure log is retained locally, separate from the historical passing runs.

The focused UI rerun after the setup correction passed all 14 tests in 43.885 seconds. The final complete offline rerun passed all 168 tests in 87.999 seconds, with Hugging Face offline flags and no live API or Docker commands. No additional acceptance or Docker result is inferred.
