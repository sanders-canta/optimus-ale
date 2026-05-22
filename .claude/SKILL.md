# SKILL.md

## Context

Build a Python CLI chat app using the Anthropic SDK. Single file, ~200 lines. The implementation must support:
- Streaming LLM responses
- Tool calling (weather + research)
- Pending state spinner during slow research calls
- Ctrl+C cancellation of in-flight calls
- Graceful handling of unpredictable API behaviour
- Persistent conversation history across turns

---

## Environment

```
# .env
ANTHROPIC_API_KEY=sk-ant-...
ELYOS_API_API_KEY=<provided key>
```

```
# pyproject.toml
anthropic
httpx
python-dotenv
```

Load with:
```python
from dotenv import load_dotenv
load_dotenv()
```

---

## Anthropic SDK — Streaming

Use `AsyncAnthropic` with the async streaming context manager (make sure response is not just dumped at the end):

```python
import anthropic

client = anthropic.AsyncAnthropic()

async with client.messages.stream(
    model="claude-sonnet-4-5",
    max_tokens=1024,
    tools=TOOLS,
    messages=conversation_history,
) as stream:
    async for text in stream.text_stream:
        print(text, end='', flush=True)

final_message = await stream.get_final_message()
```

`final_message.stop_reason` will be either
`"end_turn"` — model finished naturally
`"tool_use"` — model needs to call a tool
`CancelledError` raised — user hit Ctrl+C mid-stream, never reached a stop reason

---

## Anthropic SDK — Tool Calling

### Tool definitions

```python
TOOLS = [
    {
        "name": "get_weather",
        "description": "Get current weather for a city. Fast response (~200ms).",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name, e.g. London, Tokyo"
                }
            },
            "required": ["location"]
        }
    },
    {
        "name": "research_topic",
        "description": "Research a topic in depth. Takes 3-8 seconds. Use for questions requiring detailed research.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Topic to research, e.g. 'solar energy', 'climate change'"
                }
            },
            "required": ["topic"]
        }
    }
]
```

Note: Anthropic uses `input_schema` (not `parameters`) and does NOT wrap in `{"type": "function", "function": {...}}`.

### Tool call flow

```python
# 1. Stream first LLM response
streamed_any = False
try:
    async with client.messages.stream(...) as stream:
        async for text in stream.text_stream:
            print(text, end='', flush=True)
            streamed_any = True
        final = await stream.get_final_message()
except asyncio.CancelledError:
    if streamed_any:
        print("\n\nTool interrupted mid response.")
    else:
        print("\n\nCancelled.")
    return

# 2. If tool_use, extract the tool call block
if final.stop_reason == "tool_use":
    tool_block = next(b for b in final.content if b.type == "tool_use")
    tool_name = tool_block.name
    tool_input = tool_block.input

    # 3. Execute the tool (cancellable — especially important for research)
    try:
        result = await dispatch_tool(tool_name, tool_input)
    except asyncio.CancelledError:
        print("\n\nCancelled.")
        return  # back to prompt

    # 4. Append to history
    conversation_history.append({"role": "assistant", "content": final.content})
    conversation_history.append({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tool_block.id, "content": str(result)}]
    })

    # 5. Stream second LLM response
    try:
        async with client.messages.stream(...) as stream:
            async for text in stream.text_stream:
                print(text, end='', flush=True)
            final = await stream.get_final_message()
    except asyncio.CancelledError:
        print("\n\nCancelled.")
        return  # back to prompt
```

---

## Conversation History Format

Anthropic requires strict message alternation. Tool use and results must be interleaved:

```python
[
    {"role": "user", "content": "What's the weather in Tokyo?"},
    {"role": "assistant", "content": [tool_use_block]},         # list of content blocks
    {"role": "user", "content": [tool_result_block]},           # list of content blocks
    {"role": "assistant", "content": "The weather in Tokyo..."}, # plain string OR list
]
```

After each complete turn, append the final assistant text to history:
```python
conversation_history.append({"role": "assistant", "content": final_text})
```

---

## Elyos APIs

```python
import httpx
import os

ELYOS_BASE = "https://elyos-interview-907656039105.europe-west2.run.app"
ELYOS_HEADERS = {"X-API-Key": os.environ["ELYOS_API_KEY"]}

async def get_weather(location: str) -> dict:
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.get(
                f"{ELYOS_BASE}/weather",
                params={"location": location},
                headers=ELYOS_HEADERS
            )
            r.raise_for_status()
            return r.json()
        except httpx.TimeoutException:
            return {"error": "Weather API timed out"}
        except httpx.HTTPStatusError as e:
            return {"error": f"Weather API error {e.response.status_code}: {e.response.text}"}
        except Exception as e:
            return {"error": f"Unexpected error: {str(e)}"}

async def research_topic(topic: str) -> dict:
    async with httpx.AsyncClient(timeout=15.0) as client:  # generous timeout for 3-8s API
        try:
            r = await client.get(
                f"{ELYOS_BASE}/research",
                params={"topic": topic},
                headers=ELYOS_HEADERS
            )
            r.raise_for_status()
            return r.json()
        except asyncio.CancelledError:
            raise  # let cancellation propagate
        except httpx.TimeoutException:
            return {"error": "Research API timed out"}
        except httpx.HTTPStatusError as e:
            return {"error": f"Research API error {e.response.status_code}: {e.response.text}"}
        except Exception as e:
            return {"error": f"Unexpected error: {str(e)}"}
```

---

## Spinner During Slow Calls

Run a spinner concurrently with the research API call:

```python
import sys
import itertools

async def show_spinner(topic: str):
    """Display animated spinner while research is running."""
    spinner = itertools.cycle(['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'])
    sys.stderr.write(f'\n🔍 Researching "{topic}"... (Ctrl+C to cancel)\n')
    try:
        while True:
            sys.stderr.write(f'\r{next(spinner)} ')
            sys.stderr.flush()
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        sys.stderr.write('\r  \r')  # clear spinner line
        sys.stderr.flush()

# Usage:
spinner_task = asyncio.create_task(show_spinner(topic))
try:
    result = await research_topic(topic)
finally:
    spinner_task.cancel()
    await asyncio.gather(spinner_task, return_exceptions=True)
```

---

## Cancellation (Ctrl+C)

Wrap each conversation turn in an `asyncio.Task` so Ctrl+C cancels just that turn without killing the process:

```python
async def main():
    conversation_history = []
    print("Chat started. Type 'quit' to exit.\n")

    while True:
        user_input = await get_user_input()
        if user_input.lower() in ['quit', 'exit', 'q']:
            break

        task = asyncio.create_task(run_turn(user_input, conversation_history))
        try:
            await task
        except asyncio.CancelledError:
            print("\n\nCancelled. Returning to prompt.\n")
        except KeyboardInterrupt:
            task.cancel()
            print("\n\nCancelled. Returning to prompt.\n")
```

For Python 3.11+, `asyncio.Runner` handles SIGINT more cleanly. For broad compatibility, catch `KeyboardInterrupt` at the task await level.

---

## User Input (Non-blocking)

Use `asyncio.get_event_loop().run_in_executor` to avoid blocking the event loop on `input()`:

```python
async def get_user_input() -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: input("You: ").strip())
```

---

## API Quirk Discovery Checklist

The Elyos APIs have undocumented behaviours. While testing, log and handle:

- [ ] Non-200 status codes — what triggers them? (bad params, missing key, rate limits?)
- [ ] Response shape — is it always JSON? Are fields consistent?
- [ ] Timeout behaviour — does research ever exceed 8s?
- [ ] Empty or null fields in response
- [ ] Behaviour on empty/whitespace input params
- [ ] Behaviour on special characters in location/topic
- [ ] Whether errors have a consistent `{"error": ...}` shape or vary
- [ ] Rate limiting — any 429s under rapid calls?

Log all unexpected findings to `FINDINGS.md` for the Loom walkthrough.

---

## Complete Function Skeleton

```python
import asyncio
import os
import sys
import itertools
import httpx
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.AsyncAnthropic()
ElYOS_BASE = "https://elyos-interview-907656039105.europe-west2.run.app"
ELYOS_HEADERS = {"X-API-Key": os.environ["ELYOS_API_KEY"]}
TOOLS = [...]  # as defined above

async def get_user_input() -> str: ...
async def get_weather(location: str) -> dict: ...
async def research_topic(topic: str) -> dict: ...
async def show_spinner(topic: str): ...
async def dispatch_tool(name: str, inputs: dict) -> dict: ...
async def run_turn(user_input: str, history: list): ...
async def main(): ...

if __name__ == "__main__":
    asyncio.run(main())
```

---

## Things to Avoid

- Do NOT use `time.sleep()` — always `await asyncio.sleep()`
- Do NOT use `input()` directly in async context — use `run_in_executor`
- Do NOT swallow `asyncio.CancelledError` — always re-raise it (or let it propagate) unless you're explicitly handling cancellation at the top level
- Do NOT auto-retry the research API silently — surface failures to the user
- Do NOT exceed ~250 lines — if growing beyond that, simplify rather than abstract
