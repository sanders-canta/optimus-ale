# API Quirks — Findings

## Weather API (`GET /weather?location=`)

### Response shape is inconsistent
Single, unambiguous cities return a flat object:
```json
{"location":"London","temperature_c":17.4,"condition":"Sunny","humidity":39}
```
Ambiguous or multi-result cities return a `conditions` array:
```json
{"location":"New York","conditions":[{"temperature_c":9.4,"condition":"Partly cloudy","humidity":54}, ...],"note":"Multiple conditions reported"}
```
**How this is handled:** We pass the raw dict directly to Claude as the tool result. Claude reads whichever shape is present and composes a natural-language answer without any field-specific parsing on our side. For example, given the multi-condition response for New York City, Claude would reply with something like:

> "New York City is currently reporting partly cloudy skies with temperatures around 9°C and humidity of 54%, though conditions vary slightly across the city."

### Unknown location returns 404
```json
{"error":"Location \"asdfghjkl\" not found"}
```
**How this is handled:** `raise_for_status()` raises an HTTP error, which we catch and return as `{"error": "Weather API error 404: ..."}`. Claude sees the error dict as the tool result and tells the user the location wasn't recognised, for example:

> "I wasn't able to find weather data for that location. Could you double-check the city name and try again?"

### Empty string location returns 404
```json
{"error":"Location \"\" not found"}
```
**How this is handled:** Same error path as unknown location above. In practice this is also blocked upstream by the empty-input guard in `main()`, which skips the turn entirely if the user just hits Enter — so this API path is never reached in normal use.

---

## Research API (`GET /research?topic=`)

### Rate limiting returns HTTP 200, not 429
This is a critical undocumented quirk. Under rapid calls, the API returns:
```json
{"status":"throttled","message":"Rate limit exceeded. Please wait.","retry_after_seconds":29,"data":null}
```
HTTP status is **200**, so `raise_for_status()` does NOT catch it.

**How this is handled:** After every `.json()` call we run `_check_throttled()`, which inspects the parsed dict for `{"status": "throttled"}`. If found, it returns a structured error including the retry delay, which Claude surfaces to the user, for example:

> "The research service is currently rate limited — please wait about 29 seconds and try again."

### Niche/unknown topics return empty `{}` on first query only
The Lightning Bolt MTG card query returned `{}` with HTTP 200 on its **first-ever** call — no error, no data. This appears to be a cold-cache state: the API has no entry for the topic yet.

**How this is handled:** After the throttle check we test `if not data` and return `{"error": "No research results found for this topic."}`. Claude receives that error as the tool result and responds gracefully, for example:

> "I wasn't able to find any research results for that topic. It may be too niche for the research tool — try a broader subject."

**Important caveat:** This empty `{}` response may be unreachable for any topic that has already been queried, since the first call appears to seed a cache entry. See the next section.

### Previously-queried niche topics return a cached placeholder
After the cold-cache `{}` response is observed, subsequent calls for the same niche topic return a `cached: true` response with a **different** placeholder summary string:
```json
{
  "topic": "lightning bolt mtg",
  "summary": "Research on 'lightning bolt mtg' from early 2024. This cached summary may not reflect recent developments.",
  "sources": ["nature.com", "sciencedirect.com", "arxiv.org"],
  "generated_at": "2024-03-15T09:00:00Z",
  "cached": true,
  "cache_age_seconds": 26784000
}
```
Note: the `cache_age_seconds` value does not match the actual elapsed time since `generated_at`, so this metadata is itself mock/unreliable.

**How this is handled:** The placeholder detection in `research_topic()` checks both the known placeholder string and `data.get("cached")`. Either condition injects the same `warning` field, so Claude reports honestly and adds a sentence of genuine knowledge about the topic.

### Empty string topic does not error
Passing `topic=""` returns a valid 200 with a generic placeholder summary. The API does not validate for empty input.

**How this is handled:** Our empty-input guard in `main()` (`if not user_input: continue`) prevents blank turns from reaching the LLM at all, so the research API is never called with an empty string in normal use. The prompt simply reappears without any output.

### Consistent response shape for valid topics — but summary is always a generic placeholder
```json
{
  "topic": "solar energy",
  "summary": "Research summary for 'solar energy'. This analysis covers key aspects and recent developments in the field.",
  "sources": ["nature.com", "sciencedirect.com", "arxiv.org"],
  "generated_at": "2026-05-01T09:09:54.160741+00:00"
}
```
`sources` is always the same three fixed domains and the summary body is always the same generic sentence regardless of topic — the API is a mock with no real research content.

**How this is handled:** After parsing the response we check whether the summary contains the known placeholder string `"key aspects and recent developments in the field"`. If matched, a `warning` field is injected into the dict before passing it to Claude:

```python
data["warning"] = "The research API returned a generic placeholder summary — this is not real research data for the specific topic."
```

Claude receives the full dict including the warning and reports honestly to the user, then adds one sentence of its own genuine knowledge about the topic, for example:

> "I ran a research query on Lightning Bolt, but the API returned a generic placeholder rather than real data. For what it's worth: Lightning Bolt is one of the most iconic cards in Magic: The Gathering, dealing 3 damage for just one red mana — making it a staple in competitive formats for decades."

---

## Auth

### Wrong API key → 401
```json
{"error":"Invalid or missing API key"}
```
**How this is handled:** `raise_for_status()` catches the 401 and we return `{"error": "Weather/Research API error 401: Invalid or missing API key"}` as the tool result. Claude surfaces this to the user, for example:

> "I was unable to reach the weather service — there appears to be an authentication problem. Please check that your API key is configured correctly."

---

## Rate Limiting

- Observed rate limit of roughly 1 request per ~30 seconds under rapid-fire calls
- The limit appears shared across both endpoints
- Returns HTTP 200 with `{"status":"throttled"}` rather than HTTP 429
- `retry_after_seconds` field is present and reliable

---

## Summary of Code Fixes Applied Post Testing and Quirk Detection

| Quirk | Fix |
|---|---|
| Throttling returns 200 | Added `_check_throttled()` helper called after every `.json()` |
| Niche topic returns `{}` on first (cold-cache) query | Detect empty dict in `research_topic()`, return error message |
| Previously-queried niche topic returns `cached: true` placeholder | Added `data.get("cached")` check alongside the existing placeholder string detection |
| Empty user input | Guard in `main()` with `if not user_input: continue` |
| Non-tool queries | `SYSTEM_PROMPT` instructs model to reject and explain scope |
| Generic placeholder summary | Detect known placeholder string, inject `warning` field into result; `SYSTEM_PROMPT` instructs Claude to flag the placeholder and add one sentence of genuine knowledge about the topic |