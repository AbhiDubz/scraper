# flow.py: agentic web research loop

A small research agent written without an agent framework. Gemini decides when to search and which pages to read, a plain Python loop runs the tools, and the answer comes back with sources that are checked against the pages the agent actually read. An optional bridge lets you text it questions over iMessage.

## How it works

```
question
   |
   v
run_agent loop (flow.py, up to 8 steps)
   |-- Gemini 2.5 Flash picks a tool call
   |-- web_search  -> DDGS results (title, URL, snippet), optional recency limit
   |-- fetch_page  -> requests + trafilatura, main text, first 5,000 chars
   |-- tool results go back to the model, repeat
   v
final answer -> citation check -> returned
```

Over iMessage, two processes run side by side and talk only through one JSON endpoint:

```
iMessage -> bridge.ts (Spectrum SDK) --POST /research--> server.py (FastAPI) -> run_agent
        <------------- reply --------------------------- {"answer": ...}
```

| File | What it does |
| --- | --- |
| `flow.py` | Tools, system prompt, agent loop, citation check |
| `server.py` | FastAPI wrapper exposing `run_agent` at `POST /research` |
| `bridge.ts` | Spectrum iMessage loop: forwards each text, shows a typing indicator, replies |
| `test_citations.py` | Unit tests for the citation check (no network or API key needed) |

## Failure modes found and what changed

Reading through the agent's wrong answers turned up two recurring problems.

**1. Stale-date reasoning.** Asked about something "next" or "upcoming", the agent would report a date that had already passed. The most-linked article is often months old and describes a past event in the future tense, and the model took that framing at face value.

- `web_search` has a `timelimit` argument (`d`, `w`, `m`, `y`) passed through to DDGS, and the tool description tells the model to set it for time-sensitive questions.
- The system prompt injects today's date and requires an explicit before/after comparison for every date found, plus one more recency-limited search to confirm before answering.

These two are prompt and tool-design changes: the model still chooses whether to set `timelimit`.

**2. Citation hallucination.** The agent would cite URLs it had only seen in a search snippet, or had not seen at all.

- The loop records every page that `fetch_page` read successfully (including the final URL after redirects).
- When the model gives a final answer, every URL in it is compared against that record.
- If any cited URL was never fetched, the answer is sent back once with the list, and the model must either fetch those pages or drop the citations.
- If it still cites an unread URL, the answer is returned with a `[Citation check]` footer naming the unverified URLs.

This one is enforced in code, so it holds even when the model ignores the prompt.

## Limitations

- The citation check proves a page was read, not that the page supports the claim.
- Pages are truncated to 5,000 characters, so facts further down a long page are missed.
- The repair turn uses one of the 8 steps; a run that searches a lot can hit the step limit.
- There is no eval set yet. The failure analysis was done by reading individual runs.

## Running it

Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env        # then add GEMINI_API_KEY
python flow.py "What is the latest stable release of Python, and when was it released?"
```

Tests:

```bash
pip install pytest
python -m pytest test_citations.py
```

### iMessage bridge

Needs a Photon project with an iMessage line (project id and secret from the dashboard settings) in `.env` as `SPECTRUM_PROJECT_ID` and `SPECTRUM_PROJECT_SECRET`.

```bash
# terminal 1
uvicorn server:app --port 8000

# terminal 2
npm install
npm run bridge
```

Set `ALLOWED_SENDERS` in `.env` to a comma-separated list of phone numbers or emails to restrict who can use the line. Each message triggers several Gemini calls.
