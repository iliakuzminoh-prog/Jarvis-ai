# Jarvis Web on Render

## What this deployment provides

- One Node.js web service serves the responsive web client and its same-origin API.
- The API key for the inference provider stays on the server in Render environment variables.
- The browser sends a separate Jarvis access key. The server validates it before proxying requests.
- The service includes request-size limits, basic per-IP rate limiting, same-origin checks, security headers, and health reporting.
- No Electron runtime or paid Node dependencies are required.

## Render configuration

Create a **Web Service** from this repository:

- Branch: `feature/render-web-deploy`
- Runtime: Node
- Build command: `npm install` (there are no third-party runtime dependencies)
- Start command: `npm start`
- Plan: Free for an initial test, subject to Render's current limits and sleep behavior.
- Region: Frankfurt for a European deployment.

Set these environment variables in Render:

| Variable | Required | Purpose |
| --- | --- | --- |
| `JARVIS_WEB_ACCESS_KEY` | Yes | Random private access key, at least 32 characters. Enter the same value in the Jarvis web settings. |
| `JARVIS_INFERENCE_URL` | For AI chat | HTTPS OpenAI-compatible Chat Completions endpoint. |
| `JARVIS_API_KEY` | If provider requires it | Provider key. Kept server-side, never sent to the browser. |
| `JARVIS_MODEL_NAME` | No | Model identifier accepted by the inference endpoint. |

Do not put provider keys into the browser settings. The browser's access key and the provider's API key are different secrets.

## Local checks

```sh
npm test
npm start
```

Open `http://localhost:10000`. Without `JARVIS_INFERENCE_URL`, the website and health endpoint work, but chat correctly reports that no model is connected.

## Current limitations

This is a web client and secure proxy, not a trained general-purpose model. It does not create model weights. A reachable inference endpoint is required for AI answers. The repository's local training code is not deployed as a hosted inference service by this web deployment.
