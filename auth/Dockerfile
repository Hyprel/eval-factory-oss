# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# The sign-in service (Better Auth, server.js) on :3001. Build context is auth/:
#   docker build --platform linux/amd64 -t voice-bench-auth:local auth/
FROM node:22-trixie-slim@sha256:45721e27b64d8e502e2f73c1662ecc4ec1e21da6c750402cbff7b508b4e42298 AS node-base

FROM node-base AS deps
# The pnpm the lockfile was written with (lockfileVersion 9.0).
ARG PNPM_VERSION=12.29.0
RUN npm install -g "pnpm@${PNPM_VERSION}" && pnpm --version
WORKDIR /app/auth
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --prod

FROM node-base
# No package tools in the image that runs.
RUN rm -rf /usr/local/lib/node_modules /opt/yarn-* /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack \
           /usr/local/bin/yarn /usr/local/bin/yarnpkg

ENV NODE_ENV=production \
    AUTH_HOST=0.0.0.0 \
    AUTH_PORT=3001 \
    DATA_DIR=/app/data
WORKDIR /app/auth
COPY package.json pnpm-lock.yaml ./
COPY --from=deps /app/auth/node_modules ./node_modules
COPY server.js access.js config.js database.js database-check.js database-url.js demo-organization.js google-domain.js \
     lock.js organization.js proxy-check.js reset-password.js roles.js secret-files.js setup-code.js signup.js ./

# Non-root. Outside production it keeps a generated data/auth.secret here; in production the secret comes from
# BETTER_AUTH_SECRET and nothing is written.
RUN mkdir -p /app/data && chown node:node /app/data
USER node

EXPOSE 3001
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["node", "-e", "fetch('http://127.0.0.1:3001/healthz').then((r) => process.exit(r.ok ? 0 : 1), () => process.exit(1))"]
# AUTH_HOST=0.0.0.0 binds the compose network only; the port is never published.
# proxy-check.js first, without the proxy: a bad HTTPS_PROXY would stop Node itself before server.js can say what is wrong.
CMD ["sh", "-c", "NODE_USE_ENV_PROXY= node proxy-check.js && exec node server.js"]
