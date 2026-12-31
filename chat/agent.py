import inspect
import json
import logging
import os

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
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={"timeout": 60_000, "retry_options": {"attempts": 1}},
)

# Tools that change the inventory.
CHANGING_TOOLS = {"add_item", "remove_stock", "delete_item"}

CHECK_STOCK_FIRST = (
    "Your change may already have been applied. "
    "Please check the stock before trying again."
)


class StockMayHaveChanged(Exception):
    """The agent failed after a tool had already changed the inventory."""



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


def ask_gemini(message, previous_interaction_id):
    return client.interactions.create(
        model=MODEL,
        input=message,
        tools=TOOL_DECLARATIONS,
        system_instruction=SYSTEM_PROMPT,
        previous_interaction_id=previous_interaction_id,
    )


def start_interaction(user_message, previous_interaction_id):
    """Send the user's message. Returns the reply and whether the chat continued.

    Gemini may no longer have the earlier conversation. If it rejects the
    request, try once more without it. No tool has run yet, so this is safe.
    """
    try:
        return ask_gemini(user_message, previous_interaction_id), True
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        # No status means no answer at all. 408 and 429 mean "try later".
        # None of these say anything about the earlier conversation.
        if not previous_interaction_id or status in (None, 408, 429):
            raise
        logger.warning("Could not continue the conversation, starting a new one: %s", exc)
    return ask_gemini(user_message, None), False


def run_agent(user_message, previous_interaction_id=None, verbose=False):
    """Send a message to the agent and run tools until it produces an answer.

    Returns the answer and the interaction id to continue from. That id is never
    one with unanswered tool calls, because Gemini might refuse to continue it.
    """
    interaction, continued = start_interaction(user_message, previous_interaction_id)
    if not continued:
        previous_interaction_id = None

    stock_changed = False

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
            advice = CHECK_STOCK_FIRST if stock_changed else "Please try again."
            return reply(f"I didn't get an answer. {advice}", previous_interaction_id)

        if step == MAX_STEPS:
            break

        results = []
        for call in calls:
            output = run_tool(call.name, call.arguments)
            if call.name in CHANGING_TOOLS and "error" not in output:
                stock_changed = True

            if verbose:
                print(f"  -> {call.name}({call.arguments}) = {output}")

            results.append({
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": [{"type": "text", "text": json.dumps(output)}],
            })

        try:
            interaction = ask_gemini(results, interaction.id)
        except Exception as exc:
            if stock_changed:
                raise StockMayHaveChanged from exc
            raise

    advice = CHECK_STOCK_FIRST if stock_changed else "Please try rephrasing."
    return reply(f"I got stuck working on that. {advice}", previous_interaction_id)
