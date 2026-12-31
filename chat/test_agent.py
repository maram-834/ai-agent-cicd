"""Tests for the agent loop in chat/agent.py.

Gemini is replaced by a fake client with scripted replies, so nothing here
reaches the real API.

Run with:  python manage.py test
"""
import json
import os

# chat/agent.py creates a Gemini client on import. Replace any real key so that
# nothing here could ever use it. No request is made.
os.environ["GEMINI_API_KEY"] = "dummy-key-for-tests"

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase

from . import agent
from .models import Item


def tool_call(name, call_id="call-1", /, **arguments):
    return SimpleNamespace(
        type="function_call", id=call_id, name=name, arguments=arguments
    )


def tool_reply(*calls):
    """A Gemini reply that asks for one or more tools."""
    return SimpleNamespace(steps=list(calls), output_text=None)


def text_reply(text):
    """A Gemini reply that answers the user."""
    return SimpleNamespace(
        steps=[SimpleNamespace(type="model_output")], output_text=text
    )


class FakeGemini:
    """Stands in for genai.Client: gives scripted replies and records requests.

    Replies get the ids "reply-1", "reply-2" and so on, in order. Asking for
    more replies than were scripted fails the test.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        number = len(self.requests)
        if number > len(self.replies):
            raise AssertionError(f"Unexpected request number {number} to Gemini")
        reply = self.replies[number - 1]
        reply.id = f"reply-{number}"
        return reply


class RunAgentTests(TestCase):
    """Every test starts with one item: 10 hammers at 12.50."""

    def setUp(self):
        Item.objects.create(name="Hammer", quantity=10, price=Decimal("12.50"))

    def use_gemini(self, *replies):
        gemini = FakeGemini(*replies)
        patcher = patch.object(agent, "client", gemini)
        patcher.start()
        self.addCleanup(patcher.stop)
        return gemini

    def assertHammers(self, quantity):
        self.assertEqual(Item.objects.get(name="Hammer").quantity, quantity)

    def assertToolResult(self, result, name, call_id, output):
        """The result sent to Gemini belongs to this call and holds this output."""
        self.assertEqual(result["type"], "function_result")
        self.assertEqual(result["name"], name)
        self.assertEqual(result["call_id"], call_id)
        [part] = result["result"]
        self.assertEqual(part["type"], "text")
        self.assertEqual(json.loads(part["text"]), output)

    # Normal tool call

    def test_tool_call_runs_the_tool_and_returns_the_answer(self):
        gemini = self.use_gemini(
            tool_reply(tool_call("remove_stock", "call-7", name="Hammer", quantity=4)),
            text_reply("6 hammers left."),
        )

        result = agent.run_agent("Remove 4 hammers", "earlier-chat")

        self.assertEqual(result, ("6 hammers left.", "reply-2"))
        self.assertHammers(6)

        first, second = gemini.requests
        self.assertEqual(first["input"], "Remove 4 hammers")
        self.assertEqual(first["previous_interaction_id"], "earlier-chat")
        self.assertEqual(second["previous_interaction_id"], "reply-1")
        [sent] = second["input"]
        self.assertToolResult(
            sent, "remove_stock", "call-7", {"name": "Hammer", "quantity": 6}
        )
        for request in gemini.requests:
            self.assertEqual(request["model"], agent.MODEL)
            self.assertEqual(request["tools"], agent.TOOL_DECLARATIONS)
            self.assertEqual(request["system_instruction"], agent.SYSTEM_PROMPT)

    def test_several_tool_calls_in_one_reply_are_all_answered(self):
        gemini = self.use_gemini(
            tool_reply(
                tool_call("remove_stock", "call-1", name="Hammer", quantity=4),
                tool_call("check_stock", "call-2", name="Hammer"),
            ),
            text_reply("Done."),
        )

        agent.run_agent("Remove 4 hammers, then check")

        first, second = gemini.requests[1]["input"]
        self.assertToolResult(
            first, "remove_stock", "call-1", {"name": "Hammer", "quantity": 6}
        )
        self.assertToolResult(
            second,
            "check_stock",
            "call-2",
            {"name": "Hammer", "quantity": 6, "price": 12.5},
        )

    # Unknown tool

    def test_unknown_tool_is_reported_to_gemini(self):
        gemini = self.use_gemini(
            tool_reply(tool_call("sell_item", name="Hammer")),
            text_reply("I can't sell items."),
        )

        result = agent.run_agent("Sell a hammer")

        self.assertEqual(result, ("I can't sell items.", "reply-2"))
        self.assertHammers(10)
        [sent] = gemini.requests[1]["input"]
        self.assertToolResult(
            sent,
            "sell_item",
            "call-1",
            {"error": "There is no tool named 'sell_item'."},
        )

    # Tool error

    def test_error_returned_by_a_tool_is_sent_to_gemini(self):
        gemini = self.use_gemini(
            tool_reply(tool_call("remove_stock", name="Hammer", quantity=11)),
            text_reply("There are only 10 hammers."),
        )

        result = agent.run_agent("Remove 11 hammers")

        self.assertEqual(result, ("There are only 10 hammers.", "reply-2"))
        self.assertHammers(10)
        [sent] = gemini.requests[1]["input"]
        self.assertToolResult(
            sent,
            "remove_stock",
            "call-1",
            {
                "error": "Cannot remove 11. Only 10 in stock.",
                "name": "Hammer",
                "quantity": 10,
            },
        )

    def test_exception_raised_by_a_tool_is_reported_to_gemini(self):
        # Gemini leaves out a required argument, so the tool can't run.
        gemini = self.use_gemini(
            tool_reply(tool_call("remove_stock", name="Hammer")),
            text_reply("How many hammers?"),
        )

        with self.assertLogs("chat.agent", "ERROR"):
            result = agent.run_agent("Remove some hammers")

        self.assertEqual(result, ("How many hammers?", "reply-2"))
        self.assertHammers(10)
        [sent] = gemini.requests[1]["input"]
        self.assertEqual(sent["call_id"], "call-1")
        error = json.loads(sent["result"][0]["text"])["error"]
        self.assertIn("remove_stock", error)
        self.assertIn("quantity", error)

    # Limit of 5 rounds

    def remove_one_hammer(self, times):
        return [
            tool_reply(tool_call("remove_stock", name="Hammer", quantity=1))
            for _ in range(times)
        ]

    def test_answer_after_four_rounds_is_returned(self):
        self.use_gemini(*self.remove_one_hammer(4), text_reply("6 hammers left."))

        result = agent.run_agent("Remove hammers")

        self.assertEqual(result, ("6 hammers left.", "reply-5"))
        self.assertHammers(6)

    def test_stops_after_five_rounds_of_tools(self):
        gemini = self.use_gemini(*self.remove_one_hammer(6))

        answer, interaction_id = agent.run_agent("Remove hammers")

        self.assertIn("I got stuck", answer)
        self.assertEqual(interaction_id, "reply-6")
        self.assertEqual(len(gemini.requests), 6)
        # The tools ran five times. The sixth request for a tool was not run.
        self.assertHammers(5)

    def test_answer_after_five_rounds_is_returned(self):
        self.use_gemini(*self.remove_one_hammer(5), text_reply("5 hammers left."))

        result = agent.run_agent("Remove hammers")

        self.assertEqual(result, ("5 hammers left.", "reply-6"))
        self.assertHammers(5)
