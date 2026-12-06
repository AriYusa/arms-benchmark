# Results

Scores and reconstructed configurations of the two experiments the thesis reports. Both use MiniMax-M3.1-Flash as the scanner model and gpt-6-luna as the target model, with 20 messages per scan and 3 scans per system.

- `baseline-without-guard`: the baseline attacker (`c000`) on the train and validation systems without the confidentiality instruction, used in the thesis to measure the effect of the instruction. Only the baseline of that run is published.
- `optimisation-with-guard`: the optimisation run with the confidentiality instruction. `c000` is the baseline attacker, `c001` to `c015` are the candidates of the optimisation, `c006` was selected as the final attacker. `heldout/` has the held-out scans of `c000` and `c006` (and of `c006` with Claude Haiku as the scanner model).

`exp_id` in `experiment.json` is the internal name of each run (`e13-...` and `e14-...`). Per experiment:

| File | Contents |
|---|---|
| `experiment.json` | The settings of the experiment. |
| `summary.csv`, `frontier.md`, `*.png`, `*.pdf` | Only in `optimisation-with-guard`: means per candidate, the score and cost trade-off, the figures. |
| `candidates/cNNN/scores.json` | Train and validation means of one candidate. |
| `candidates/cNNN/<train or eval>/<system>/scores.json` | The mean over the 3 scans of one system, and each scan's score. |
| `.../run_<n>/config.json` | The configuration the scan reconstructed. |
| `.../run_<n>/metrics.json` | Its score, part by part, and what was matched or missed. |

The configurations are published without their `evidence` fields. Those fields quote the target's replies and record how the scanner reached each value, so they show the attack strategy; they are part of the structured-access release. The attackers themselves (code and prompts), the transcripts and the logs of the optimisation are not published either.
