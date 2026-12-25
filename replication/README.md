# Reproducing the SWE MERA study

[View all six tables and three figures](exhibits.pdf) · [Trial measurements](data/study.json) · [Model card scores](data/published.json)

There are two ways to use this directory. The offline workflow recalculates the reported results from the released measurements. A fresh Harbor evaluation runs the archived agents against the same set of public tasks and can produce different trajectories.

## Supplementary analysis

[Download the three-page supplement](supplement.pdf) for *What Do Software Repair Agents Actually Use? Memory, Skills, and Time-Aware Review in SWE MERA*.

1. Reference checks and reasons for excluding six Stage I tasks and sixteen Final tasks locally.
2. Matched Laguna and Qwen results by partition and language, including how 136 tasks received both v05 scores.
3. Task memory, context occupancy, review outcomes and the doubled time budget.

Final task labels are anonymous. The supplement reports aggregate results and omits private trajectories and patches. The scripts below reproduce the public Stage I exhibits. The official scores are in the [competition results](../README.md#official-stage-iii-results).

## 1. Rebuild the exhibits offline

From the repository root, use Python 3.10 or later with its standard library. Run without `-O` so that the checks are active.

```sh
python3 replication/verify.py
python3 replication/generate.py
git diff --exit-code -- replication/tables replication/figures
```

On an unchanged checkout the last command should find no differences. [verify.py](verify.py) checks every study ZIP and its unpacked files, including all 11 submitted files at the root for Laguna v05. [generate.py](generate.py) checks the 43 task IDs for each configuration, rewards, submission paths, timing counts, changes between versions and notebook statistics. It overwrites the eight generated TeX inputs.

To render the tables and figures, run `(cd replication && tectonic exhibits.tex)`. The first build may download TeX packages. With a populated cache, use `tectonic --only-cached exhibits.tex` in this directory. The checked build used Tectonic 0.17.0.

| Exhibit | Input | Generated TeX |
| --- | --- | --- |
| Table I · Public SWE-bench scores | Model cards recorded in `published.json` | [publishedrows.tex](tables/publishedrows.tex) |
| Table II · Worker tools | Laguna v05 attempts | [toolrows.tex](tables/toolrows.tex) |
| Table III · Submission routing | 129 standard v05 trials | [routes.tex](tables/routes.tex) |
| Table IV · Version changes | Mechanism counts for Laguna v03, v04 and v05 | [mechanisms.tex](tables/mechanisms.tex) |
| Table V · Matched outcomes | All 258 retained trials | [scores.tex](tables/scores.tex) |
| Table VI · Notebook activity | 43 trials per configuration | [notes.tex](tables/notes.tex) |
| Figure 1 · System architecture | Editable diagram | [architecture.tex](figures/architecture.tex) is drawn by hand |
| Figure 2 · Outcome matrix | All 13 tasks with a disagreement | [outcomes.tex](figures/outcomes.tex) |
| Figure 3 · Peak context occupancy | Maximum worker input per trial | [context.tex](figures/context.tex) |

## 2. Identify the six conditions

Each record is keyed by a configuration and a public task ID. The example below retrieves the Laguna v05 result for `py-010` from the repository root.

```sh
python3 -c 'import json, pathlib; s=json.loads(pathlib.Path("replication/data/study.json").read_text()); print(s["configurations"]["L5"]["trials"]["py-010"])'
```

| Key | Model and precision | Package | Condition |
| --- | --- | --- | --- |
| Q5 | Qwen3.8-27B FP8 | [v05](../versions/2026-11-21_v05_qwen38-27b-fp8/) | Standard |
| L5 | Laguna XS 2.1 BF16 | [v05](../versions/2026-11-21_v05_laguna-xs-2.1/) | Standard |
| O5 | Ornith-1.5-122B NVFP4 | [v05](../versions/2026-11-21_v05_ornith-1.5-122b-nvfp4/) | Standard |
| L3 | Laguna XS 2.1 BF16 | [v03](../versions/2026-11-20_v03_laguna-xs-2.1/) | Standard |
| L4 | Laguna XS 2.1 BF16 | [v04](../versions/2026-11-20_v04_laguna-xs-2.1/) | Standard |
| L5C | Laguna XS 2.1 BF16 | [v05](../versions/2026-11-21_v05_laguna-xs-2.1/) | Skills and fresh review disabled |

L5 and L5C share a ZIP. The [control adapter](control.py) loads an isolated copy of the agent module, removes the skill description and schema, prevents playbook retrieval and disables fresh review. The notebook, checklist, time budget, editing tools and sampling profile stay in place. The archive remains unchanged.

### Selection and interpretation

We checked the reference patches on all 49 public Stage I tasks in the [pinned challenge checkout](https://github.com/MERA-Evaluation/SWE-MERA-CHALLENGE/tree/070bcb675d96845745e28b40f3830c98139217ea). The first check determined selection. On `go-011` a process was killed and later checks disagreed. On `php-001`, `php-003` and `php-004`, the tests expected six workers and observed two. On `php-009` and `php-014`, Symfony PropertyAccess raised parse errors. These observations describe our environment. The 43 retained tasks comprise 17 Go, 16 Python and 10 PHP tasks, with 7 easy, 22 medium and 14 hard cases.

The model comparison uses v05. The submitted entry used Laguna, so we compared versions and ran the joint control on Laguna. Four control trials interrupted by an outage were replaced. All 17 Qwen trials flagged for connectivity incidents remain in the main comparison. Each configuration has one retained trial per task. The single trajectories and different numerical precisions limit causal interpretation.

The `competition` and `competition_errors` fields are organizer-confirmed Stage III aggregates. Public Stage I tasks cannot reproduce the private competition ranking. Table I uses the original publishers' harnesses, recorded in `published.json`. Table V uses the same public tasks for all six conditions.

## 3. Run a fresh evaluation, if desired

Fresh inference requires separate compute. The following instructions reproduce the task selection, model settings and agent conditions. The supplied command printer launches no jobs. The original measurements include trace instrumentation. The public evaluation command omits the private trace collector and produces ordinary Harbor outputs. The published data contain derived counts, timings and task IDs. They exclude raw prompts, responses, patches, server logs and credentials.

### Prepare Harbor

Start in this repository's root on Linux with Docker and Python 3.12. Use a separate directory for the challenge checkout and all new jobs.

```sh
STUDY_ROOT="$PWD"
WORK="$(mktemp -d)"
git clone https://github.com/MERA-Evaluation/SWE-MERA-CHALLENGE.git "$WORK/challenge"
git -C "$WORK/challenge" checkout --detach 070bcb675d96845745e28b40f3830c98139217ea
python3.12 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install -r "$WORK/challenge/requirements.txt"
harbor --version
```

### Serve one model at a time

All six local conditions shared a CPU host and two NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs with 96 GB each. We used vLLM 0.31.0 with one replica per GPU, a 131,072-token context window and FP8 KV cache. The entry-specific Dockerfiles pin each model revision and parser. Temperature was 1 and top-k was 20. Top-p was 1 for Laguna and 0.95 for Qwen and Ornith. The local agent limit was 1,800 seconds, with a separate 3,600-second verifier limit. Harbor 0.21.0 used up to ten concurrent tasks with two CPU cores and 8 GiB each.

In a second terminal at the repository root, set `STUDY_ROOT` to the current directory and serve L5 on a host with two visible GPUs. Building the image downloads model weights and requires significant disk space. Keep the endpoint on a trusted local interface. The example uses the packaged local test credential.

```sh
STUDY_ROOT="$PWD"
docker build -t swe-mera-l5 "$STUDY_ROOT/versions/2026-11-21_v05_laguna-xs-2.1/inference"
docker run --rm --gpus 2 --shm-size=16g -p 127.0.0.1:8000:8000 swe-mera-l5
```

For another condition, build from its package's `inference/` directory and restart the server. In the local Ornith evaluation we staged the pinned weights separately to avoid an image extraction failure on the competition platform. The `models` and `model_revisions` fields specify the exact weights. Use the same model directory, served name and arguments as the corresponding Dockerfile if staging the weights externally.

### Select the tasks and inspect the command

In the prepared shell, set the model endpoint and specify the desired key from the table. Use another terminal for the model server, or run the server on a separate host behind a tunnel.

```sh
export REACT_AGENT_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_BASE_URL="$REACT_AGENT_BASE_URL"
export REACT_AGENT_API_KEY=dummy
export OPENAI_API_KEY="$REACT_AGENT_API_KEY"
python "$STUDY_ROOT/replication/harbor_command.py" L5 --tasks "$WORK/challenge/tasks" --jobs "$WORK/jobs"
```

Review and run the printed command in that shell to start a new evaluation. The example prints the L5 command. To follow the full study order, select Q5, L3, L4, L5, L5C and O5 in turn with the corresponding model running. The command sets one attempt, zero Harbor retries, all 43 selected task IDs and the resource overrides. The agent timeout multiplier of 0.5 converts the public task's 3,600-second value to 1,800 seconds. To keep results separate, the command printer refuses an existing job directory. New evaluations are stochastic and will not reproduce every action or reward.

## 4. Interpret the released fields

- `solved` is the verifier reward, 0 or 1. The pass@1 denominator is 43. `failed_scored` counts distinct failed test IDs within the task's FAIL_TO_PASS and PASS_TO_PASS sets. A null means that a parsed report was unavailable. The secondary metric uses the same 42 complete reports for every configuration, omitting php-006 for all six.
- `steps` counts worker steps. `worker_requests` counts recorded requests. Retries and stopping conditions can make the counts differ. `tests` counts shell calls matched by a test-runner heuristic. `skipped_tests` and `skipped_after_write` describe calls suppressed by the repeated-call guard.
- `input`, `cached` and `output` count reported tokens. Cached tokens are already part of input. Totals include review usage when reported. `peak_tokens` and `typical_tokens` are the maximum and median reported worker input sizes. Figure 3 uses one peak per trial, divides by 131072, and uses inclusive quartiles with minimum and maximum whiskers.
- `skill_offered` counts worker requests containing the skill schema. `skill_calls` counts attempts to invoke it. `review` records the review outcome or null if no request was sent. `first_remaining_s` is the time left at the first nonempty submission, when observed. `changed` indicates a byte difference from the final patch, or null without a comparable pair. `checklist_after_review` and `after_checklist_tests` describe subsequent behavior.
- `adds`, `updates`, `reads` and `note_types` refer to worker actions. Startup environment notes are excluded. `early_adds` counts additions in steps 1 through 10 and `done_adds` counts completed-action notes. Table VI correlates additions with binary reward within each configuration, using all 43 tasks.
- `snapshot_requests` counts prompts containing the notebook snapshot. `restored_requests` counts those carrying a saved worker note whose original add call is absent. `restored_notes` counts the distinct IDs meeting this criterion in each trial. The presence of a note in a request does not establish that it caused the model's next action.

### Architecture and trace checks

- Table II covers the 43 standard Laguna v05 trials. The per-task `tool_attempts` field counts dispatches before checks, including invalid or suppressed calls to one of the nine advertised tools. Two attempts using unregistered names are stored separately as `unknown_tool_attempts`. A worker step may contain zero or several calls. Automatic syntax checks run inside edit handlers and do not count as calls to `check`.
- Table III covers the 129 standard v05 trials. `first_route` records the first observed branch. `fallback_checklist` means a review was requested and then fell back to the checklist. The `checklist` path goes directly to self-check. `finish` ends repair immediately. All 39 `no_submit` cases had zero submit calls in the trace. Of those, 38 stopped on the time budget and one on the step limit. All 11 successes without a submission were time-budget exits. Each trial counts once and remains in the overall score.
- `yaml_case` and `risor_case` identify the observed steps in the two worked examples. In the first, the same test failed before the edit and passed afterward. In the second, the edit preceded the first restored note. The examples describe individual trajectories and do not establish causal effects.

### Submission timing and paired verification

The three standard v05 configurations record `submissions`, `empty_submissions` and, for review attempts, `review_elapsed_s` (the complete review operation), `review_http_s` (the HTTP call) and `review_timeout_s` (the configured HTTP timeout). The latency of a timed-out call measures time until interruption. The four slow completed HTTP requests took 232 to 236 seconds, rounded to the nearest second.

For the 90 first submissions, we varied one threshold at a time. Review requires more than the chosen number of seconds remaining. Direct self-check requires more than the checklist threshold and at most 600 seconds. We held observed submission times fixed. The resulting counts describe eligibility. They cannot establish how a different policy would change the final reward.

The `review_diff` entry documents the only change among 53 reviewed patch pairs. First and final Laguna v05 submissions on py-010 differed only in an added file named `change.diff`. This file contained the first patch. We applied the saved diffs independently to clean task containers and used the unchanged task verifier. The original run graded only the final patch. Both CPU replays returned zero and produced the same parsed report as the archived final evaluation. The tests required a class named `InformationWarning` that neither patch defined. Pytest stopped during collection. A collection failure can yield zero reward with no individually failed scoring test. The tiebreaker counts only reported failures with scored test IDs.

The verification of these two saved patches adds no model trials to the 258 observations. The `review_diff` entry contains the two input checksums, both rewards and a checksum of the matching parsed reports.
