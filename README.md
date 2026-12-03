# Laguna XS 2.1 repair agent for SWE MERA

Competition artifact accompanying *A Single-Worker Repair Agent with Task-Local Memory and Budgeted Patch Review for SWE MERA* by Ivan Zaytsev.

The `v05` tag contains the submission manifest, the Harbor worker in `custom_agent/`, and the inference container definition in `inference/`. The worker uses one checkout per task and can request a fresh-context review of its patch from the same model.

The files in those three paths were extracted from `v05_laguna-xs-2.1.zip` (SHA-256: `640c1f9a6038ca2938adb64849cedac724ab9380112a4d1343372d88bf2af1a4`). For the evaluation runner and benchmark instructions, see the [organizers’ repository](https://github.com/MERA-Evaluation/SWE-MERA-CHALLENGE).

## Submission history

[Browse all 15 packaged versions](versions/), including the baseline, initial model configurations, v03, v04, v04fast, and v05.
