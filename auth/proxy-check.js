// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Run before server.js, without NODE_USE_ENV_PROXY (Dockerfile): with it, Node reads the proxy settings before any of our
 * code and answers a bad one with a stack trace that shows the value, password included. Same rule as
 * backend/app/outbound.py proxy_url.
 */
const bad = ["HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"].find((name) => {
  const value = process.env[name];
  if (!value) return false;
  return !/^https?:\/\/[^\s/?#]+\/?$/i.test(value) || !URL.canParse(value);
});
if (bad) {
  console.error(`voice-bench auth: refusing to start: ${bad} is not a proxy address: write it like http://proxy.example.com:3128 (with http:// or https://; percent-encode special characters in a user name or password)`);
  process.exit(1);
}
