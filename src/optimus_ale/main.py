import asyncio
import os
import sys
import itertools
import httpx
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
ELYOS_BASE = "https://elyos-interview-907656039105.europe-west2.run.app"
ELYOS_HEADERS = {"X-API-Key": os.environ["ELYOS_API_KEY"]}

# This is great to handle if it is asked random stuff
SYSTEM_PROMPT = (
    "You are a specialized assistant that can only help with two things: "
    "checking the weather for a city, and researching topics in depth. "
    "When a research tool result includes a 'warning' field indicating a generic placeholder, "
    "tell the user the API did not return real data, then add one short sentence of your own genuine knowledge about the topic. "
    "If the user asks anything else, respond with exactly: "
    "'I can only help with weather queries and topic research. "
    "Please ask me the weather in a city or to research an interesting topic.'"
)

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


async def get_user_input() -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: input("You: ").strip())


def _check_throttled(data: dict) -> dict | None:
    if isinstance(data, dict) and data.get("status") == "throttled":
        secs = data.get("retry_after_seconds", "?")
        return {"error": f"API rate limited. Please wait {secs}s before trying again."}
    return None


async def get_weather(location: str) -> dict:
    async with httpx.AsyncClient(timeout=10.0) as http:
        try:
            r = await http.get(f"{ELYOS_BASE}/weather", params={"location": location}, headers=ELYOS_HEADERS)
            r.raise_for_status()
            data = r.json()
            return _check_throttled(data) or data
        except httpx.TimeoutException:
            return {"error": "Weather API timed out"}
        except httpx.HTTPStatusError as e:
            return {"error": f"Weather API error {e.response.status_code}: {e.response.text}"}
        except Exception as e:
            return {"error": f"Unexpected error: {str(e)}"}


async def research_topic(topic: str) -> dict:
    async with httpx.AsyncClient(timeout=45.0) as http: # 45 second timeout gives a good margin for the API to respond without it being too long
        try:
            r = await http.get(f"{ELYOS_BASE}/research", params={"topic": topic}, headers=ELYOS_HEADERS)
            r.raise_for_status()
            data = r.json()
            throttled = _check_throttled(data)
            if throttled:
                return throttled
            if not data:
                return {"error": "No research results found for this topic."}
            if "key aspects and recent developments in the field" in data.get("summary", "") or data.get("cached"):
                data["warning"] = "The research API returned a generic placeholder summary — this is not real research data for the specific topic."
            return data
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException:
            return {"error": "Research API timed out"}
        except httpx.HTTPStatusError as e:
            return {"error": f"Research API error {e.response.status_code}: {e.response.text}"}
        except Exception as e:
            return {"error": f"Unexpected error: {str(e)}"}


async def show_spinner(topic: str):
    spinner = itertools.cycle(["thinking...", "thinking really hard...", "thinking extra hard..."])
    sys.stderr.write(f'\n🔍 Researching "{topic}"... (Ctrl+C to cancel)\n')
    try:
        while True:
            sys.stderr.write(f"\r{next(spinner)} ")
            sys.stderr.flush()
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        sys.stderr.write("\r  \r")
        sys.stderr.flush()


async def dispatch_tool(name: str, inputs: dict) -> dict:
    if name == "get_weather":
        location = inputs["location"]
        spinner_task = asyncio.create_task(show_spinner(location))
        try:
            return await get_weather(location)
        finally:
            spinner_task.cancel()
            await asyncio.gather(spinner_task, return_exceptions=True)
    if name == "research_topic":
        topic = inputs["topic"]
        spinner_task = asyncio.create_task(show_spinner(topic))
        try:
            return await research_topic(topic)
        finally:
            spinner_task.cancel()
            await asyncio.gather(spinner_task, return_exceptions=True)
    return {"error": f"Unknown tool: {name}"}


async def run_turn(user_input: str, history: list):
    history.append({"role": "user", "content": user_input})
    turn_start = len(history) - 1

    def rollback():
        del history[turn_start:]

    # First LLM stream
    streamed_any = False
    try:
        async with client.messages.stream(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=history,
        ) as stream:
            async for text in stream.text_stream:
                print(text, end="", flush=True)
                streamed_any = True
            final = await stream.get_final_message()
    except asyncio.CancelledError:
        rollback()
        if streamed_any:
            print("\n\nTool interrupted mid response.")
        else:
            print("\n\nCancelled.")
        return

    # Tool call path
    if final.stop_reason == "tool_use":
        tool_block = next(b for b in final.content if b.type == "tool_use")

        try:
            result = await dispatch_tool(tool_block.name, tool_block.input)
        except asyncio.CancelledError:
            rollback()
            print("\n\nCancelled.")
            return

        history.append({"role": "assistant", "content": final.content})
        history.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": tool_block.id, "content": str(result)}]
        })

        # Second LLM stream
        try:
            async with client.messages.stream(
                model="claude-sonnet-4-5",
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=history,
            ) as stream:
                async for text in stream.text_stream:
                    print(text, end="", flush=True)
                    streamed_any = True
                final = await stream.get_final_message()
        except asyncio.CancelledError:
            rollback()
            if streamed_any:
                print("\n\nTool interrupted mid response.")
            else:
                print("\n\nCancelled.")
            return

    final_text = next(
        (b.text for b in final.content if hasattr(b, "text")),
        ""
    )
    if final_text:
        history.append({"role": "assistant", "content": final_text})
    print()


async def main():
    conversation_history = []
    print("Chat started. Type 'quit' to exit.\n")

    while True:
        user_input = await get_user_input()
        if user_input.lower() in ["quit", "q"]:
            break
        if not user_input:
            continue

        task = asyncio.create_task(run_turn(user_input, conversation_history))
        try:
            await task
        except (asyncio.CancelledError, KeyboardInterrupt):
            asyncio.current_task().uncancel()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def main_sync():
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main_sync()
