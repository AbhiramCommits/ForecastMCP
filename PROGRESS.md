# Progress

| Phase | Status |
| --- | --- |
| Run the agent eval with a real LLM planner | Done. DeepSeek against the rules, 20 M5 questions x 3 runs, `results/agent_eval_llm.json` |
| Investigate the Chronos calibration | Done. Sampling fixed, conformal correction studied, `results/chronos_calibration.json` |
| Add a second real dataset | Done. 100 M5 products, now the main dataset for benchmark, fine-tuning and agent |
| Restructure the README | Done. "What I learned" is left to fill in |

Bugs fixed on the way: ensemble weights in the benchmark and the agent used the window being scored, coverage counted float
rounding as misses, WQL divided by zero for windows without sales, and the agent eval counted a forecast of the wrong product as
a success.
