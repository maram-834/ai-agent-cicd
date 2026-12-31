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
- When asked about cost or price, retrieve the item's unit price using check_stock, then calculate: quantity × price × (1 + VAT rate).
"""

MAX_STEPS = 5

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def run_tool(name, arguments):
    """Run one tool. Problems come back as an error the model can read."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"There is no tool named '{name}'."}
    try:
        return function(**arguments)
    except Exception as exc:
        logger.exception("Tool %s failed", name)
        return {"error": f"The tool '{name}' failed: {exc}"}


def run_agent(user_message, previous_interaction_id=None, verbose=False):
    """Send a message to the agent and run tools until it produces an answer."""

    interaction = client.interactions.create(
        model=MODEL,
        input=user_message,
        tools=TOOL_DECLARATIONS,
        system_instruction=SYSTEM_PROMPT,
        previous_interaction_id=previous_interaction_id,
    )

    # One extra pass, so the reply to the last round of tools is read too.
    for step in range(MAX_STEPS + 1):
        calls = [s for s in interaction.steps if s.type == "function_call"]

        if not calls:
            return interaction.output_text, interaction.id

        if step == MAX_STEPS:
            break

        results = []
        for call in calls:
            output = run_tool(call.name, call.arguments)

            if verbose:
                print(f"  -> {call.name}({call.arguments}) = {output}")

            results.append({
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": [{"type": "text", "text": json.dumps(output)}],
            })

        interaction = client.interactions.create(
            model=MODEL,
            input=results,
            tools=TOOL_DECLARATIONS,
            system_instruction=SYSTEM_PROMPT,
            previous_interaction_id=interaction.id,
        )

    return "I got stuck working on that. Please try rephrasing.", interaction.id