import inspect
import json
import logging
import os
from time import monotonic, sleep

from google import genai

from .tools import TOOL_DECLARATIONS, TOOL_FUNCTIONS

logger = logging.getLogger(__name__)

MODEL = "gemini-3.8-flash"

SYSTEM_PROMPT = """You are an inventory assistant for a small warehouse.

You help the user check and update stock by calling the tools available to you.

Rules:
- Always use a tool to answer questions about stock. Never guess or rely on memory.
- If a tool returns an error, explain the problem to the user in plain language.
- Before deleting an item entirely, make sure that is what the user meant.
- Keep your answers short and factual.
- When asked about cost or price, retrieve the item's unit price using check_stock, then calculate: quantity × price.
- Add VAT only if the user gave a VAT rate: quantity × price × (1 + VAT rate). Never assume a rate. If the user gave none, show the price without VAT and say that VAT is not included.
"""

MAX_STEPS = 5

# Without a timeout, a request that Gemini never answers would hang forever.
# Milliseconds, and one retry, so a dead connection fails after about 2 minutes.
# The library must not retry 429 and 5xx itself: ask_gemini does that, and both
# together would double the requests and the waiting.
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={
        "timeout": 60_000,
        "retry_options": {"attempts": 1, "http_status_codes": [408, 409]},
    },
)

# Seconds to wait before each retry when Gemini is busy.
RETRY_WAITS = (1, 2, 4, 8)

# The most time one user message may lose to busy errors, over all its requests.
MAX_BUSY_SECONDS = 25

# Tools that change the inventory.
CHANGING_TOOLS = {"add_item", "remove_stock", "delete_item"}


class GeminiBusy(Exception):
    """Gemini stayed busy through every retry, and no stock was changed."""


class FailedAfterChange(Exception):
    """The agent failed after changing the stock. The text tells the user what changed."""


def describe_change(call, output):
    """Say what a tool changed, for example "Added. Hammer: 10 in stock."."""
    if call.name == "delete_item":
        return f"Deleted. {output['deleted']} is no longer in the inventory."
    verb = "Added" if call.name == "add_item" else "Removed"
    price = ""
    if call.name == "add_item" and call.arguments.get("price") is not None:
        price = f", price {output['price']:.2f}"
    return f"{verb}. {output['name']}: {output['quantity']} in stock{price}."


def describe_failure(changes):
    return f"{' '.join(changes)} Then Gemini stopped working, so nothing else was changed."


def is_busy(exc):
    """True for the errors that mean "try later": 429 and every 5xx."""
    status = getattr(exc, "status_code", None)
    return status is not None and (status == 429 or 500 <= status < 600)


class BusyTime:
    """Counts the seconds one user message has lost to busy errors."""

    def __init__(self):
        self.seconds = 0


def run_tool(name, arguments):
    """Run one tool. Problems come back as an error the model can read."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"There is no tool named '{name}'."}
    try:
        inspect.signature(function).bind(**arguments)
    except TypeError as exc:
        logger.warning("Wrong arguments for tool %s: %s", name, exc)
        return {"error": f"Wrong arguments for the tool '{name}': {exc}."}
    try:
        return function(**arguments)
    except Exception:
        # The model may repeat this to the user, so the details stay in the log.
        logger.exception("Tool %s failed", name)
        return {"error": f"The tool '{name}' failed because of an internal problem."}


def ask_gemini(message, previous_interaction_id, busy_time):
    """Send one request, and send it again if Gemini is busy.

    Only the request is repeated. Tools run outside this function, so a retry
    can never run one twice.
    """
    for wait in (*RETRY_WAITS, None):
        started = monotonic()
        try:
            return client.interactions.create(
                model=MODEL,
                input=message,
                tools=TOOL_DECLARATIONS,
                system_instruction=SYSTEM_PROMPT,
                previous_interaction_id=previous_interaction_id,
            )
        except Exception as exc:
            if not is_busy(exc):
                raise
            busy_time.seconds += monotonic() - started
            if wait is None or busy_time.seconds + wait > MAX_BUSY_SECONDS:
                raise
            logger.warning("Gemini is busy, trying again in %s s: %s", wait, exc)
        sleep(wait)
        busy_time.seconds += wait


def start_interaction(user_message, previous_interaction_id, busy_time):
    """Send the user's message. Returns the reply and whether the chat continued.

    Gemini may no longer have the earlier conversation. If it rejects the
    request, try once more without it. No tool has run yet, so this is safe.
    """
    try:
        return ask_gemini(user_message, previous_interaction_id, busy_time), True
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        # No status means no answer at all. 408, 429 and 5xx mean "try later".
        # None of these say anything about the earlier conversation.
        if not previous_interaction_id or status in (None, 408) or is_busy(exc):
            raise
        logger.warning("Could not continue the conversation, starting a new one: %s", exc)
    return ask_gemini(user_message, None, busy_time), False


def run_agent(user_message, previous_interaction_id=None, verbose=False):
    """Send a message to the agent and run tools until it produces an answer.

    Returns the answer and the interaction id to continue from. That id is never
    one with unanswered tool calls, because Gemini might refuse to continue it.

    Raises GeminiBusy or FailedAfterChange if Gemini fails. See those classes.
    """
    busy_time = BusyTime()
    try:
        interaction, continued = start_interaction(
            user_message, previous_interaction_id, busy_time
        )
    except Exception as exc:
        if is_busy(exc):
            raise GeminiBusy from exc
        raise
    if not continued:
        previous_interaction_id = None

    changes = []  # what the tools changed, in words for the user

    def reply(text, interaction_id):
        if not continued:
            text = f"(I lost track of our earlier messages, so this is a new chat.) {text}"
        return text, interaction_id

    # One extra pass, so the reply to the last round of tools is read too.
    for step in range(MAX_STEPS + 1):
        calls = [s for s in interaction.steps or [] if s.type == "function_call"]

        if not calls:
            text = (interaction.output_text or "").strip()
            if text and interaction.status not in ("failed", "cancelled"):
                return reply(text, interaction.id)
            logger.error(
                "Gemini gave no answer (status %s, interaction %s)",
                interaction.status, interaction.id,
            )
            if changes:
                return reply(describe_failure(changes), previous_interaction_id)
            return reply("I didn't get an answer. Please try again.", previous_interaction_id)

        if step == MAX_STEPS:
            break

        results = []
        for call in calls:
            output = run_tool(call.name, call.arguments)
            if call.name in CHANGING_TOOLS and "error" not in output:
                changes.append(describe_change(call, output))

            if verbose:
                print(f"  -> {call.name}({call.arguments}) = {output}")

            results.append({
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": [{"type": "text", "text": json.dumps(output)}],
            })

        try:
            interaction = ask_gemini(results, interaction.id, busy_time)
        except Exception as exc:
            if changes:
                raise FailedAfterChange(describe_failure(changes)) from exc
            if is_busy(exc):
                raise GeminiBusy from exc
            raise

    if changes:
        text = f"{' '.join(changes)} Then I got stuck, so nothing else was changed."
    else:
        text = "I got stuck working on that. Please try rephrasing."
    return reply(text, previous_interaction_id)
