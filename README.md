# Reliable LLM Gateway Lab

A small Python and FastAPI gateway for learning how to handle LLM provider failures. Applications call one HTTP endpoint with the same request format whether the gateway routes to a local mock, DeepSeek, or Cohere.

## What works today

- `POST /v1/chat/completions` accepts a model alias and text messages and returns a normalized assistant response. It implements a limited, non-streaming subset of the OpenAI chat completions API.
- Two deterministic mock providers let you run the gateway locally without API keys. DeepSeek and Cohere adapters support live calls when explicitly enabled and configured with the corresponding API key.
- The gateway validates provider output and classifies upstream rate limits, service failures, timeouts, and connection errors.
- The execution policy uses a shared 20-second provider budget and passes the remaining time to HTTP adapters. The mock retry and failover routes allow one extra attempt on rate limits or service unavailability. Live routes make a single attempt.

```mermaid
flowchart TD
    A["POST /v1/chat/completions"] --> B["Validate request and resolve model alias"]
    B --> C["Execute provider plan within budget"]
    C --> D["Mock or live provider adapter"]
    D --> E["Validate output and return completion or error"]
    D -->|"Eligible mock failure"| C
```

## Run locally

From the repository root, use Python 3.11 and the same dependency versions as [CI](.github/workflows/python-tests.yml).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install fastapi==0.115.12 pydantic==2.11.4 uvicorn==0.34.2 httpx==0.28.1 pytest==8.3.5
python -m uvicorn main:app --reload
```

In a second terminal, send a request to the default mock route.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"Hello"}]}'
```

The response contains `Mock A received: Hello` in `choices[0].message.content`.

Run the test suite with `python -m pytest -q` from the activated environment. The tests exercise routing and failure handling without making live provider calls.

## Project status

This is an active engineering lab. Observability, token and cost accounting, client access controls, and load benchmarks are planned. See the [system overview](docs/PROJECT_OVERVIEW.md) for the intended architecture and [main.py](main.py) and [reliability.py](reliability.py) for the current request flow and execution policy.
