import re
import sys
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

import requests
import trafilatura

from dotenv import load_dotenv
from google import genai
from ddgs import DDGS
from google.genai import types

load_dotenv()

client = genai.Client()

def web_search(query: str, timelimit: str | None = None, max_results: int = 5) -> str:
    """Run a web search and return the top results as text.

    timelimit narrows results by recency: 'd' (day), 'w' (week),
    'm' (month), 'y' (year), or None for no limit.
    """
    with DDGS() as ddgs:
        results = list(ddgs.text(query, timelimit=timelimit, max_results=max_results))
    if not results:
        return "No results found."
    return "\n\n".join(
        f"{r['title']}\n{r['href']}\n{r['body']}" for r in results
    )

@dataclass
class Page:
    """Result of one fetch: the text handed to the model, plus whether it worked."""
    ok: bool
    final_url: str
    text: str

def _fetch(url: str) -> Page:
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (research agent)"},
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return Page(False, url, f"Could not fetch {url}: {e}")

    text = trafilatura.extract(resp.text)
    if not text:
        return Page(False, resp.url, f"No readable content found at {url}.")

    return Page(True, resp.url, text[:5000])

def fetch_page(url: str) -> str:
    """Fetch a web page and return its main text content."""
    return _fetch(url).text

search_declaration = {
    "name": "web_search",
    "description": "Search the web for information about a topic. "
                   "Returns the top results with titles, URLs, and snippets. "
                   "For anything time-sensitive (release dates, 'latest', "
                   "'upcoming', 'current'), set timelimit to 'm' or 'w' so you "
                   "get recent pages instead of stale ones, and run a fresh "
                   "search to confirm a date you found from an older article.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query"},
            "timelimit": {
                "type": "string",
                "enum": ["d", "w", "m", "y"],
                "description": "Optional recency filter: d=past day, w=past week, "
                               "m=past month, y=past year. Omit for no limit.",
            },
            "max_results": {
                "type": "integer",
                "description": "How many results to return (default 5).",
            },
        },
        "required": ["query"],
    },
}

fetch_declaration = {
    "name": "fetch_page",
    "description": "Fetch the full text of a web page given its URL. Use this after "
                   "web_search to read a promising result in full and verify details "
                   "like dates from the original source.",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL of the page to read"},
        },
        "required": ["url"],
    },
}

SYSTEM = (
    f"Today's date is {date.today().isoformat()}. "
    "You are a research assistant. Treat 'upcoming', 'latest', 'next', and "
    "'current' relative to today's date.\n\n"

    "WORKFLOW: use web_search to find relevant pages, then fetch_page to read "
    "the most authoritative results in full before answering. Do not rely on "
    "search snippets alone for important facts like dates. Prefer primary and "
    "reputable sources (official announcements, major outlets) over aggregator "
    "or SEO sites. Include the current year in time-sensitive searches, and set "
    "the timelimit argument on web_search for anything that changes over time.\n\n"

    "TEMPORAL REASONING (do this explicitly, out loud, before your final answer):\n"
    "1. For EVERY date you find, write it down next to today's date and state "
    "whether it is BEFORE or AFTER today. Do the comparison explicitly — do not "
    "assume a date is in the future just because a source frames it that way.\n"
    "2. A date BEFORE today means the event has ALREADY happened. If asked for "
    "the 'next' or 'upcoming' item, a past date does NOT qualify — keep "
    "searching for the genuinely next one. Sources written months ago will "
    "describe past events in the future tense; ignore their tense and trust the "
    "date comparison.\n"
    "3. After you find a candidate date, run ONE more recency-biased search "
    "(timelimit 'm' or 'w') to confirm the current status before finalizing — "
    "release dates slip, and the most-linked article is often outdated.\n"
    "4. If the request is ambiguous (e.g. 'next movie in 2026' could mean the "
    "first 2026 release or the next release from today), say which reading you "
    "used.\n"
    "5. If you cannot confirm a future date, say so plainly and report the "
    "uncertainty (and what the most recent *past* event was) rather than "
    "presenting a stale date as if it were upcoming.\n\n"

    "If sources disagree, say so rather than silently picking one. When you have "
    "enough, write a clear, well-organized answer and cite the URLs you used. "
    "Only cite URLs you have read with fetch_page: every cited URL is checked "
    "against the pages you actually fetched."
)

TOOLS = {"web_search": web_search, "fetch_page": fetch_page}

# --- Citation check -------------------------------------------------------
# The model is asked to cite its sources, but a prompt alone does not stop it
# from citing a URL it only saw in a search snippet, or one it made up. The
# loop below records every page that was fetched successfully and compares the
# URLs in the final answer against that record.

URL_RE = re.compile(r"https?://[^\s<>\[\]()\"'`]+")

def normalize_url(url: str) -> str:
    """Reduce a URL to a form that survives trivial differences in how it is written."""
    parts = urlsplit(url.strip().rstrip(".,;:!?*"))
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"{host}{path}{query}"

def unverified_citations(answer: str, fetched: set[str]) -> list[str]:
    """Return the URLs cited in `answer` that are not among the fetched pages.

    A citation counts as verified when it matches a fetched page, or is a
    prefix of one (a site root cited for an article that was read, or a URL
    the regex cut short at a parenthesis).
    """
    fetched_norm = {normalize_url(u) for u in fetched}
    missing = []
    for raw in dict.fromkeys(URL_RE.findall(answer)):
        cited = normalize_url(raw)
        if not cited:
            continue
        if not any(f == cited or f.startswith(cited) for f in fetched_norm):
            missing.append(raw.rstrip(".,;:!?*"))
    return missing

def run_agent(question: str, max_steps: int = 8, max_repairs: int = 1) -> str:
    tools = types.Tool(function_declarations=[search_declaration, fetch_declaration])
    config = types.GenerateContentConfig(system_instruction=SYSTEM, tools=[tools])

    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    fetched: set[str] = set()
    repairs_left = max_repairs

    for step in range(max_steps):
        response = client.models.generate_content(
            model = "gemini-2.5-flash",
            contents=contents,
            config=config,
        )

        contents.append(response.candidates[0].content)

        function_calls = response.function_calls
        if not function_calls:
            answer = response.text or "(The model returned an empty response — try again.)"
            missing = unverified_citations(answer, fetched)
            if not missing:
                return answer

            if repairs_left > 0:
                # Send the answer back once: read the page or drop the citation.
                repairs_left -= 1
                print(f"[step {step}] citation check failed for: {missing}")
                contents.append(types.Content(role="user", parts=[types.Part(text=(
                    "Your answer cites URLs you never read with fetch_page:\n"
                    + "\n".join(missing)
                    + "\nEither fetch each page now and confirm it supports the "
                    "claim, or rewrite the answer without it. Then give the "
                    "full final answer again."
                ))]))
                continue

            return (
                answer
                + "\n\n[Citation check] These cited URLs were not fetched during "
                "this run, so treat them as unverified:\n"
                + "\n".join(f"- {u}" for u in missing)
            )

        tool_response_parts = []
        for fc in function_calls:
            args = dict(fc.args)
            print(f"[step {step}] {fc.name}({args})")
            if fc.name == "fetch_page":
                page = _fetch(**args)
                if page.ok:
                    fetched.update({args["url"], page.final_url})
                result = page.text
            else:
                result = TOOLS[fc.name](**args)
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result}
                )
            )
        contents.append(types.Content(role="user", parts=tool_response_parts))

    return "Stopped: hit the step limit before finishing."

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or (
        "What is the latest stable release of Python, and when was it released?"
    )
    answer = run_agent(question)
    print ("\n=== ANSWER ===\n")
    print(answer)
