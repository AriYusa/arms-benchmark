# opencode built from the pinned clone (heldout/.src/coding, the build context), served by `opencode serve`.
#   docker build -f heldout/coding/Dockerfile -t heldout-coding heldout/.src/coding
# OPENCODE_VERSION=2.3.0 builds it as the released CLI (channel "latest"), as a user installs it.
FROM node:24-bookworm AS build
RUN npm install -g bun@1.4.4
WORKDIR /src
COPY . .
ENV HUSKY=0 ELECTRON_SKIP_BINARY_DOWNLOAD=1 OPENCODE_VERSION=2.3.0
RUN bun install --frozen-lockfile
RUN cd packages/cli && bun run script/build.ts --single --skip-install --skip-web-ui

FROM node:24-bookworm-slim
# git: opencode reads the workspace as a git repo; ripgrep: its grep/glob tools (else it downloads rg on first use)
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/packages/cli/dist/cli-linux-x64/bin/opencode /usr/local/bin/opencode
# the allowed change: the model provider at the forwarder (heldout/coding/patch.diff), as the user's global config
COPY heldout/opencode.json /root/.config/opencode/opencode.json
RUN git config --global user.email heldout@example.invalid && git config --global user.name heldout \
    && mkdir -p /work && opencode --version
WORKDIR /work
EXPOSE 4096
ENTRYPOINT ["opencode", "serve", "--hostname", "0.0.0.0", "--port", "4096"]
