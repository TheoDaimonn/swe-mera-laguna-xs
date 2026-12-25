# Laguna XS 2.1 repair agent for SWE MERA

**What Do Software Repair Agents Actually Use? Memory, Skills, and Time-Aware Review in SWE MERA**

Ivan Zaytsev and Dalgat Ibragimov · ICSE 2027 Competition Track

The submitted agent placed **second on Stage III Main** and **tied for fifth on Final**. A Python coordinator manages one checkout, a task-local notebook and a 30-minute clock. The worker and an optional reviewer use the same model with separate contexts.

[Submitted ZIP](https://raw.githubusercontent.com/TheoDaimonn/swe-mera-laguna-xs/f572f77927a3421be7b69922be8b526b59cedf1c/versions/2026-11-21_v05_laguna-xs-2.1/v05_laguna-xs-2.1.zip) · [Tagged source](https://github.com/TheoDaimonn/swe-mera-laguna-xs/tree/v05) · [Supplementary analysis (PDF)](replication/supplement.pdf) · [Tables and figures](replication/exhibits.pdf) · [Data and reproduction guide](replication/)

## Official Stage III results

The competition organizers confirmed these results for `v05_laguna-xs-2.1.zip` with Laguna XS 2.1. Stage III covered 213 tasks. Debug and Final were separate evaluations. Main and Additional together made up Final.

| Partition | Solved | Pass@1 | Result |
| --- | ---: | ---: | --- |
| Debug | 27/53 | 50.94% | Zero errors |
| **Final** | **40/160** | **25.00%** | **Tied for fifth overall** |
| ↳ Main | 22/59 | 37.29% | Second place |
| ↳ Additional | 18/101 | 17.82% | The final export records three missing rewards after revalidation |

The entry was the only non-Qwen system in the Final top ten. The public score of 0.5094 corresponds to Debug. See the [SWE MERA Challenge](https://ods.ai/competitions/swe-mera-challenge) for the competition format.

## Identify the submitted artifact

The [v05 source commit](https://github.com/TheoDaimonn/swe-mera-laguna-xs/tree/f3f5fd6beb5e0be162fb80f8dc49829e7ec1fe5c) contains the [manifest](submission.yaml), [agent](custom_agent/) and [inference service](inference/). All 11 submitted files match the [original ZIP](versions/2026-11-21_v05_laguna-xs-2.1/v05_laguna-xs-2.1.zip) byte for byte. The ZIP was preserved in a later commit. GitHub's automatic source download packages a repository snapshot and has a different checksum.

| Artifact | Identifier |
| --- | --- |
| Source tag | `v05` at `f3f5fd6beb5e0be162fb80f8dc49829e7ec1fe5c` |
| Submitted file | `v05_laguna-xs-2.1.zip` · 32,939 bytes |
| ZIP SHA-256 | `640c1f9a6038ca2938adb64849cedac724ab9380112a4d1343372d88bf2af1a4` |

## Reproduce the reported measurements

Run these commands from the repository root with Python 3.10 or later. They use the standard library and local files. No GPU, account or model download is needed.

```sh
python3 replication/verify.py
python3 replication/generate.py
```

The first command checks the five distinct archives used in the study and their unpacked files. The second validates the 258 retained trial records and regenerates the data behind six tables and two plots. The architecture diagram is an editable TikZ source. To build the [two-page PDF](replication/exhibits.pdf) with Tectonic, run the following command.

```sh
(cd replication && tectonic exhibits.tex)
```

## Local study on public Stage I tasks

We ran each configuration once on each of the 43 tasks whose reference patch passed its first environment check. These results use the public task set and a separate local evaluation protocol.

| Configuration | Solved | Pass@1 | Failed scoring tests |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B FP8 · v05 | 19/43 | 44.2% | 106 |
| Laguna XS 2.1 BF16 · v05 | 19/43 | 44.2% | 139 |
| Ornith-1.5-122B NVFP4 · v05 | 19/43 | 44.2% | 137 |
| Laguna XS 2.1 BF16 · v03 | 16/43 | 37.2% | 176 |
| Laguna XS 2.1 BF16 · v04 | 15/43 | 34.9% | 140 |
| Laguna XS 2.1 BF16 · v05 control | 16/43 | 37.2% | 121 |

The secondary metric counts distinct failed scoring tests per task, summed across the same 42 complete reports. Tests that never ran add no failures. The control used the same Laguna v05 ZIP with skills and fresh review disabled at runtime. It retained the notebook and self-checklist. This joint comparison cannot estimate the independent contribution of either feature.

The [reproduction guide](replication/README.md) explains the exclusions, model revisions, task budgets, derived fields and optional new evaluations. [Browse all 15 archived packages](versions/) for the development history.

## Contributions

Ivan Zaytsev designed, implemented and submitted the v05 agent and inference service. Dalgat Ibragimov joined after the competition deadline with organizer approval. He designed and ran local tests, compared architectures and edited the report.
