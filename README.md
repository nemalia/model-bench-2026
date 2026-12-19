# Nemalia model bench 2026

Aggregated results and analysis scripts of the Nemalia benchmark of ten open-weight language models, published with the report *Testing local language models: benchmark report* (Nemalia team, Proxima Nexus, December 2026).

The benchmark asks each model to draft grounded business answers on one workstation (AMD Ryzen AI Max+ 395, 128 GB of unified memory, no discrete GPU, llama.cpp server with Vulkan). There are 24 tasks: eleven business situations asked in French and in English, plus two variants (I-04b in French, I-10b in English). Each task is asked three times and scored by deterministic checks. A configuration passes (GO) when at least 75% of calls fully pass, the 95th-percentile call time is at most 60 s, and no reply is unreadable.

This repository holds what is needed to check the report's numbers: scores per configuration and per task, the confidence intervals, and the figures. It does not hold the tasks, the source documents, the prompts or the model replies.

## Contents

| Path | What it holds |
|---|---|
| `data/configurations.csv` | All 62 measurements (37 distinct settings, 4,068 scored calls): calls, passed, pass rate, 95% interval, French and English pass rates, p50 and p95 call time, median time to first token, median generation speed, unreadable replies, verdict, llama.cpp build. Report Table 14 (Appendix B). The two run 9 measurements (Mistral 5 Nano preview and a Gemma 4 26B-A4B control) are provisional (report Section 4.5 and Appendix E.1). |
| `data/per-task.csv` | Fully passed calls per measurement and task. Input of the bootstrap. |
| `data/main-table.csv` | The GO set: the 9 configurations of the current state that meet every criterion, all measured in run 10. Report Table 8. |
| `data/sampling.csv` | Sampling and server settings of the GO set. Report Table 18. |
| `data/pareto.csv` | The current state: accuracy and p95 of the latest complete measurement of each configuration on a released build, with the Pareto flag (frontier drawn over the configurations that meet every criterion). Report Figure 2. |
| `data/per-situation.csv`, `data/per-check.csv` | Results of the GO set by situation and by check. Report Figure 7 and Table 11. |
| `data/failure-taxonomy.csv` | Failed calls of the GO set by category, after the manual review described in Section 6.1. Report Table 12. |
| `data/ttft-by-prompt-length.csv` | Time to first token at 1k, 4k, 8k and 15k prompt tokens. Report Table 10. |
| `data/call-counts.csv` | Scored calls per run. Report Table 6. |
| `data/test-time-by-model.csv` | Model time spent answering scored calls, by model and run, in minutes. Report Figure 8. |
| `data/bootstrap-results.csv` | Output of `scripts/bootstrap.py`: every interval and paired difference of the report. |
| `scripts/bootstrap.py` | 95% intervals and paired differences: bootstrap over the 24 tasks, 10,000 draws, seed 54. Python standard library only. |
| `scripts/figures.py` | Figures 1, 2 and 7 of the report from the CSV files. |

Labels such as `gemma4-26b-a4b-off-card-schema` name a setting: model, thinking level, `card` for the developer's recommended sampling (greedy otherwise), `16e` for the exploratory 16-expert setting, `schema` when the full reply schema was enforced (runs 7 and 10).

## Reproduce

```
python -m pip install numpy matplotlib
python scripts/bootstrap.py data/per-task.csv data/bootstrap-results.csv
python scripts/figures.py data figures
```

`bootstrap.py` writes and prints the interval of each measurement and the paired differences against the reference configuration (Gemma 4 26B-A4B, thinking off, run 5). The report's figures were computed in three passes, each with its own random stream seeded with 54; the script replays them in the same order, so every figure is reproduced exactly. Pass A gives every 95% interval of a pass rate in the report (`data/configurations.csv`: every measurement with 72 calls). Pass B gives the paired differences of Section 5.1 against the reference; it also replays the draws of a call-time bootstrap so the stream stays aligned (call times per task are not published). Pass C gives the paired differences of the run 7 configurations against the same reference. Pass D gives the paired differences of Section 5.1 of version 3.1: each run 10 configuration of the GO set against the highest-scoring one, Gemma 4 26B-A4B, thinking off, greedy, run 10. Passes B and C also compute intervals of pass rates on their own streams; these can differ from pass A by one or two points at their edges, and the report uses the pass A ones.

## Notes

- Scores are given as recorded with the checks of the report. Section 6.1 of the report lists the check faults found afterwards (I-07, the French I-06 check, and the I-06 checks that take a numbered list of next steps for a ranking) and their effect; `failure-taxonomy.csv` reflects that review, the pass rates do not.
- The two 16-expert configurations of Qwen4-35B-A3B use a setting outside the developer's specification and are exploratory.
- Run 9 used a pre-release llama.cpp build (b13464, from the official ggml-org/llama.cpp CI) and a community GGUF of a preview model: `ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF`, BF16-MXFP4, SHA-256 `1ed7ebcf…a243` and `c420b9e4…5d3f`. Its measurements are provisional and are not part of `main-table.csv`, `pareto.csv` or the per-situation and per-check files.
- Run 10 measured the 14 configurations that met every criterion after run 7 again, on llama.cpp release v1.2.0 (build b13368, official Windows Vulkan binary) with AMD Adrenalin 26.12.1; it is the current state for those settings. Run 7 had started the server without the common flags (report Section 4.4).
- Rows of later runs are appended at the end of `per-task.csv`, so every earlier interval stays unchanged.
- Time to first token for the trial and runs 1 and 2 was measured to the first token of the visible answer.

## Licence

Code (`scripts/`): MIT, see `LICENSE`. Data (`data/`) and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), attribution "Nemalia team, Proxima Nexus".

Prepared by the Nemalia team, Proxima Nexus, with the help of AI tools.
