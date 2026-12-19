# Reliable LLM Gateway

Reliable LLM Gateway exposes one HTTP endpoint for applications that use multiple LLM providers. It centralizes request validation, model routing, provider response normalization, and failure handling. DeepSeek and Cohere adapters handle live requests, while deterministic mock routes let developers test gateway behavior locally and in CI.

## API and routing

`POST /v1/chat/completions` accepts a model alias and a list of text messages. It returns a normalized assistant response through a limited, non-streaming subset of the OpenAI Chat Completions API.

| Model alias | Execution policy |
| --- | --- |
| `mock-model` | Single attempt against mock provider A |
| `mock-model-b` | Single attempt against mock provider B |
| `mock-retry` | Retry mock provider A once on an eligible failure |
| `mock-fallback` | Try mock provider B after an eligible failure from A |
| `deepseek-flash` | Single attempt through the DeepSeek adapter |
| `cohere-command-r7b` | Single attempt through the Cohere adapter |

Live provider access is opt-in and requires provider credentials. The local quickstart uses a mock route and requires no credentials.

## Execution and failure handling

The gateway resolves the model alias into an attempt plan and applies a shared 20-second execution budget. The budget includes backoff and time spent on provider attempts. Live HTTP adapters receive the time remaining when each attempt starts, and the gateway discards a completion that arrives after the deadline.

Only rate limits and provider unavailability qualify for another attempt on the designated mock routes. Timeouts, connection errors, and invalid provider responses terminate the plan.

| HTTP status | Gateway outcome |
| --- | --- |
| `404` | Unknown model alias |
| `422` | Request failed schema validation |
| `429` | Upstream provider rate limit |
| `502` | Upstream connection failed, rejected the request, or returned an invalid response |
| `503` | Provider unavailable, disabled, or unconfigured |
| `504` | Upstream timeout or gateway deadline exceeded |

## Run locally

From the repository root, use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install fastapi==0.115.12 pydantic==2.11.4 uvicorn==0.34.2 httpx==0.28.1 pytest==8.3.5
python -m uvicorn main:app
```

Send a request from a second terminal.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"Hello"}]}'
```

The response contains `Mock A received: Hello` in `choices[0].message.content`.

## Code and tests

| Path | Responsibility |
| --- | --- |
| `main.py` | HTTP contract, model routing, and error mapping |
| `reliability.py` | Attempt limits, backoff, and deadline handling |
| `providers/` | Provider-specific HTTP requests and response parsing |
| `tests/` | Gateway, adapter, and failure-handling tests |

Run `python -m pytest -q` in the activated environment. The suite runs without live provider calls. [GitHub Actions runs it on pull requests and pushes to `main`.](https://github.com/anudeepreddy332/reliable-llm-gateway-lab/blob/main/.github/workflows/python-tests.yml)

## Project status

The API and provider execution path are implemented. Planned work includes client authentication and admission controls, request tracing and metrics, token and cost accounting, and reproducible load benchmarks. [System overview](https://github.com/anudeepreddy332/reliable-llm-gateway-lab/blob/main/docs/PROJECT_OVERVIEW.md)
