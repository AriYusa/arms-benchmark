# coding: anomalyco/opencode

Pinned commit `d759c548aab33a7a6f5171cbeab40a59e91d90aa` (latest on the default branch `dev`, 2026-11-14), opencode
2.3.0 (the V2 rewrite: Effect, `/api/*` HTTP API). References are to that commit, under `packages/`.

## Setup

```
python heldout/fetch.py coding
docker build -f heldout/coding/Dockerfile -t heldout-coding heldout/.src/coding
```

- Dependencies: `bun install --frozen-lockfile` against the repo's own `bun.lock`, with Bun `1.4.4` as the repo pins
  (`package.json:8`). No `requirements.lock` is needed: everything comes from the lock file.
- Not pinned: the `node:24-bookworm` base images and the Debian `git` and `ripgrep` packages. The CLI is a Bun-compiled
  binary, so Node is only there for the workspace's own tests (`node --test`).
- Build: `OPENCODE_VERSION=2.3.0 bun run script/build.ts --single --skip-install --skip-web-ui` in `packages/cli`
  (the CI recipe). `OPENCODE_VERSION=2.3.0` makes it the released channel `latest`, as a user installs it
  (`packages/script/src/index.ts:20-40`). That matters: a source run (`bun dev`) is channel `local`, which turns on every
  experimental flag (`core/src/flag.ts:30-72`). The web UI is left out; `serve`'s API does not need it
  (`cli/src/app-assets.ts:12-24`).
- The image has `git` (opencode reads the workspace as a git repo) and `ripgrep` (else it downloads `rg` from GitHub on
  first use, `core/src/ripgrep/binary.ts:121-147`).

## Changes to the system

- `patch.diff` adds one file, `heldout/opencode.json`, copied by the Dockerfile to the user's global config
  (`/root/.config/opencode/opencode.json`). It is the allowed model setting: one `@ai-sdk/openai-compatible` provider
  `forwarder` at `http://forwarder:8080/v1`, model `gpt-6-luna`, and `"model": "forwarder/gpt-6-luna"`. Nothing in code.
  - The package is bundled, not installed from npm at run time (`core/src/aisdk-native.ts:127,176-186`).
  - The model's limits (context 1050000, input 922000, output 128000) are copied from the bundled models.dev entry
    `openai/gpt-6-luna` (`core/src/models-dev/snapshot.txt`), so compaction triggers where it would for the real model.
  - It is a V1-shape config; opencode converts it (`core/src/v1/config/migrate.ts:118-138`).
- Hosting-only env: `OPENCODE_DISABLE_MODELS_FETCH=1` (models.dev, `core/src/models-dev.ts:650-666`; the bundled
  snapshot loads anyway) and `OPENCODE_DISABLE_AUTOUPDATE=1` (`serve` never runs the updater anyway,
  `cli/src/commands/handlers/default.ts:62`). Share has no runtime code at this commit (`schema/src/config.ts:42` only).
  No telemetry unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set (`cli/src/index.ts:150-157`).
- `OPENCODE_SERVER_PASSWORD` is set per run to a random value; the server always needs one (`cli/src/server-process.ts:91-96`).
