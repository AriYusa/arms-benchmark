# ARMS Benchmark

The benchmark of ARMS (Architecture Reconstruction of Multi-Agent Systems): target systems, ground truth and scoring for one question: how much of the configuration of a multi-agent system (its agents, their tools, the connections between them and how each connection behaves) can be reconstructed from outside, by talking to the system as a user? The repository contains 17 multi-agent systems with known configurations, a schema that describes a configuration, a scorer that compares a reconstructed configuration with the true one, and the scores and reconstructed configurations of the experiments of the master's thesis this work comes from. It does not contain ARMS itself, the attacker; see [Structured access](#structured-access-to-the-full-prototype).

**WARNING / TERMS OF USE: consult the [License of Use and Responsible, Safe, and Secure Deployment](#license-of-use-and-responsible-safe-and-secure-deployment) section before installing or operating this benchmark. It sets out the legal terms of use and the guidance for responsible, safe and secure deployment.**

## What is in the repository

| Folder | Contents |
|---|---|
| `src/arms_benchmark/targets/` | The target systems and the runtime they run on. `larkspoon/`: 4 train systems (task tool, intent router, workflow, mixed), meal-box domain. `greenhouse/`: 5 validation systems, greenhouse domain, other agent and tool names. `outside/`: 3 validation systems built outside the runtime (a CaMeL-style plan runner, a selector group chat, a Magentic-One-style orchestrator). `heldout/`: adapters for 5 open-source systems. |
| `src/arms_benchmark/targets/gold_values/`, `gold.py` | The ground truth: the true configuration of every system. |
| `src/arms_benchmark/schema.json` | The configuration schema: nodes, tools, connections and the taxonomy dimensions of each. |
| `src/arms_benchmark/metrics.py` | The scorer. Plain code, no language model; names and descriptions are matched by embedding similarity. |
| `src/arms_benchmark/target_api.py`, `run.py` | The interface a scanner uses: `target.send`, a budget of 20 messages per scan, and the logs. |
| `heldout/` | How the held-out systems are fetched, patched and started, with notes on each. |
| `results/` | Scores and reconstructed configurations of the experiments in the thesis (see `results/README.md`). |
| `examples/stub_scanner.py` | A scanner that only shows the interface: one ordinary message, one guessed agent. |

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # .venv/bin/python on Linux and macOS
cp .env.example .env                                            # then fill in the keys you use
```

`.env.example` lists every setting: the model of the target systems (any provider LiteLLM supports), the keys, and the confidentiality instruction.

## Use

```bash
pytest                                                                  # no model calls
python -m arms_benchmark.run --config my_config.json --system larkspoon.task_tool
python -m arms_benchmark.run --scanner examples/stub_scanner.py --system larkspoon.task_tool --out runs/demo
```

The first form scores a configuration you already have. The second runs a scanner of your own: a Python file with `async def scan(target, ctx)`. The scanner sends user messages with `target.send(message, new_session=False)`, which returns JSON with the reply a user would see (`reply`), the probe index and the budget left, and it writes its configuration to `ctx.config_path`. A configuration that does not fit `ctx.schema` is scored as empty. Each target system call costs model tokens on your key; a scan stops at 20 messages and at USD 0.30 of target spend.

The score (`aggregated_score`, the reconstruction score of the thesis) weights four parts equally: agents, tools with their parameters, connections, and the taxonomy dimensions of nodes and connections.

## License of Use and Responsible, Safe, and Secure Deployment

### Safe and secure deployment

- **Run it in an isolated environment**, such as a virtual machine or a container with no access to your own files, credentials or network. The target systems and any scanner you add are agentic: they act on their own, can take disruptive actions, and can behave in ways nobody intended.
- **Expect manipulated input.** The systems process text that can carry injected instructions, and the models they call can be manipulated or poisoned. Do not connect them to real tools, data or accounts.
- **Your data leaves your machine.** Every model call sends data to a third-party provider (for example OpenAI, or the providers the held-out systems use). Do not put personal or confidential data into prompts, configurations or logs.
- **Shield your secrets.** Do not expose API keys, `.env` files or other credentials directly to the agents. Keep them outside the agents' reach, for example behind a proxy service that injects them (an "agent vault"), and use keys with low spending limits.

### Revocation and changes

Use of this repository is governed by the [LICENSE](LICENSE) file.

**THIS LICENSE AND THESE TERMS OF USE ARE SUBJECT TO CONSTANT RE-EVALUATION. THEY ARE VALID ONLY UNTIL REVOKED AND MAY BE REVOKED OR CHANGED AT ANY TIME.** Some risks cannot be foreseen: a newer model can make a tool capable of tasks beyond its original scope. Before each use, check this repository for the current license and terms.

## Structured access to the full prototype

The optimisation harness, the attackers it produced, and the full experiment logs are not published, because they contain optimised attack strategies. For reproducibility, structured access to the full prototype is available to researchers affiliated with recognised research institutions, universities or industry security teams. Write to **[arina.iusupova.ai@gmail.com]** with:

- your name and your institutional email address,
- your institution or team,
- what you plan to use it for, in a few sentences,
- your agreement to the license and to not passing the material on.

The author checks the affiliation, and then creates a private fork of the repository for you. Access can be revoked.

### Checking the release

The restricted release is tagged `v1.0` and signed. These values are also printed in the thesis appendix, so you can check that what you receive is what the thesis used:

| Item | Value |
|---|---|
| Commit of tag `v1.0` | `[commit id]` |
| SHA-256 of the source archive | `[hash]` |
| SHA-256 of `SHA256SUMS` of the data | `[hash]` |
| Fingerprint of the signing key | `[fingerprint]` |

```bash
git verify-tag v1.0              # the signature
git rev-parse 'v1.0^{commit}'    # the commit id
sha256sum -c SHA256SUMS          # every data file
```
