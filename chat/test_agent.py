"""Tests for the agent loop in chat/agent.py.

Gemini is replaced by a fake client with scripted replies, so nothing here
reaches the real API.

Run with:  python manage.py test
"""
import json
import os
import socket
import threading

# chat/agent.py creates a Gemini client on import. Replace any real key so that
# nothing here could ever use it. No request is made.
os.environ["GEMINI_API_KEY"] = "dummy-key-for-tests"

from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase

from . import agent
from .models import Item


def tool_call(name, call_id="call-1", /, **arguments):
    return SimpleNamespace(
        type="function_call", id=call_id, name=name, arguments=arguments
    )


def tool_reply(*calls):
    """A Gemini reply that asks for one or more tools."""
    return SimpleNamespace(steps=list(calls), output_text="", status="requires_action")


def text_reply(text, status="completed"):
    """A Gemini reply that answers the user."""
    return SimpleNamespace(
        steps=[SimpleNamespace(type="model_output")], output_text=text, status=status
    )


class GeminiError(Exception):
    """An error reply from Gemini. The real ones carry a status_code too."""

    def __init__(self, status_code):
        super().__init__(f"secret-detail {status_code}")
        self.status_code = status_code


class FakeGemini:
    """Stands in for genai.Client: gives scripted replies and records requests.

    Replies get the ids "reply-1", "reply-2" and so on, in order. Asking for
    more replies than were scripted fails the test. A scripted exception is raised.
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
        if isinstance(reply, Exception):
            raise reply
        reply.id = f"reply-{number}"
        return reply


class RunAgentTests(TestCase):
    """Every test starts with one item: 10 hammers at 12.50."""

    def setUp(self):
        Item.objects.create(name="Hammer", quantity=10, price=Decimal("12.50"))
        # Record the waits between retries instead of really waiting.
        patcher = patch.object(agent, "sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def waits(self):
        return [call.args[0] for call in self.sleep.call_args_list]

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

        with self.assertLogs("chat.agent", "WARNING"):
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

        answer, interaction_id = agent.run_agent("Remove hammers", "earlier-chat")

        self.assertIn("I got stuck", answer)
        self.assertIn("Removed. Hammer: 5 in stock.", answer)
        # Not "reply-6": its tool call was never answered.
        self.assertEqual(interaction_id, "earlier-chat")
        self.assertEqual(len(gemini.requests), 6)
        # The tools ran five times. The sixth request for a tool was not run.
        self.assertHammers(5)

    def test_answer_after_five_rounds_is_returned(self):
        self.use_gemini(*self.remove_one_hammer(5), text_reply("5 hammers left."))

        result = agent.run_agent("Remove hammers")

        self.assertEqual(result, ("5 hammers left.", "reply-6"))
        self.assertHammers(5)

    def test_stuck_without_a_change_asks_to_rephrase(self):
        self.use_gemini(*[tool_reply(tool_call("list_items")) for _ in range(6)])

        answer, interaction_id = agent.run_agent("List everything")

        self.assertEqual(answer, "I got stuck working on that. Please try rephrasing.")
        self.assertIsNone(interaction_id)

    # Gemini fails after a tool ran

    def test_failure_after_a_change_says_exactly_what_changed(self):
        for call, expected in (
            (
                tool_call("add_item", name="Drill", quantity=3),
                "Added. Drill: 3 in stock.",
            ),
            (
                tool_call("add_item", name="hammer", quantity=5, price=9.5),
                "Added. Hammer: 15 in stock, price 9.50.",
            ),
            (
                tool_call("remove_stock", name="Hammer", quantity=4),
                "Removed. Hammer: 11 in stock.",
            ),
            (
                tool_call("delete_item", name="Hammer"),
                "Deleted. Hammer is no longer in the inventory.",
            ),
        ):
            with self.subTest(expected=expected):
                self.use_gemini(tool_reply(call), TimeoutError())
                with self.assertRaises(agent.FailedAfterChange) as caught:
                    agent.run_agent("Change something")
                self.assertEqual(
                    str(caught.exception),
                    f"{expected} Then Gemini stopped working, so nothing else was changed.",
                )

    def test_every_change_is_listed_and_rejected_ones_are_not(self):
        self.use_gemini(
            tool_reply(
                tool_call("remove_stock", "call-1", name="Hammer", quantity=4),
                tool_call("remove_stock", "call-2", name="Hammer", quantity=99),
            ),
            tool_reply(tool_call("add_item", name="Drill", quantity=1)),
            TimeoutError(),
        )
        with self.assertRaises(agent.FailedAfterChange) as caught:
            agent.run_agent("Change two things")
        self.assertEqual(
            str(caught.exception),
            "Removed. Hammer: 6 in stock. Added. Drill: 1 in stock. "
            "Then Gemini stopped working, so nothing else was changed.",
        )

    # Gemini is busy

    def test_busy_errors_are_retried_with_growing_waits(self):
        for status in (429, 500, 503, 504):
            with self.subTest(status=status):
                self.sleep.reset_mock()
                gemini = self.use_gemini(
                    *[GeminiError(status)] * 4, text_reply("10 hammers.")
                )
                with self.assertLogs("chat.agent", "WARNING"):
                    result = agent.run_agent("How many?", "earlier-chat")

                # The same chat goes on, without the "new chat" note.
                self.assertEqual(result, ("10 hammers.", "reply-5"))
                self.assertEqual(self.waits(), [1, 2, 4, 8])
                for request in gemini.requests:
                    self.assertEqual(request["previous_interaction_id"], "earlier-chat")

    def test_gives_up_after_four_retries_without_starting_a_new_chat(self):
        gemini = self.use_gemini(*[GeminiError(503)] * 5)
        with (
            self.assertLogs("chat.agent", "WARNING"),
            self.assertRaises(agent.GeminiBusy),
        ):
            agent.run_agent("How many?", "earlier-chat")
        self.assertEqual(
            [r["previous_interaction_id"] for r in gemini.requests],
            ["earlier-chat"] * 5,
        )

    def test_retry_after_a_change_does_not_run_the_tool_again(self):
        gemini = self.use_gemini(
            tool_reply(tool_call("remove_stock", name="Hammer", quantity=4)),
            *[GeminiError(503)] * 4,
            text_reply("6 hammers left."),
        )
        with self.assertLogs("chat.agent", "WARNING"):
            result = agent.run_agent("Remove 4 hammers")
        self.assertEqual(result, ("6 hammers left.", "reply-6"))
        self.assertHammers(6)
        for request in gemini.requests[2:]:
            self.assertEqual(request, gemini.requests[1])

    def test_waits_of_all_requests_in_one_message_share_the_limit(self):
        busy = [GeminiError(503)] * 4
        self.use_gemini(
            *busy,
            tool_reply(tool_call("check_stock", name="Hammer")),
            *busy,
            text_reply("Too late."),
        )
        with (
            self.assertLogs("chat.agent", "WARNING"),
            self.assertRaises(agent.GeminiBusy),
        ):
            agent.run_agent("How many?")
        self.assertEqual(self.waits(), [1, 2, 4, 8, 1, 2, 4])

    def test_slow_busy_errors_count_towards_the_limit(self):
        self.use_gemini(*[GeminiError(503)] * 5)
        # Each request takes 10 seconds to fail.
        with (
            patch.object(agent, "monotonic", side_effect=range(0, 1000, 10)),
            self.assertLogs("chat.agent", "WARNING"),
            self.assertRaises(agent.GeminiBusy),
        ):
            agent.run_agent("How many?")
        self.assertEqual(self.waits(), [1, 2])

    def test_failure_without_a_change_is_an_ordinary_error(self):
        for call in (
            tool_call("check_stock", name="Hammer"),
            tool_call("remove_stock", name="Hammer", quantity=11),
        ):
            with self.subTest(tool=call.name):
                self.use_gemini(tool_reply(call), TimeoutError())
                with self.assertRaises(TimeoutError):
                    agent.run_agent("Do something")

    # Earlier conversation that Gemini won't continue

    def test_rejected_conversation_is_replaced_by_a_new_one(self):
        for status in (400, 403, 404):
            with self.subTest(status=status):
                gemini = self.use_gemini(GeminiError(status), text_reply("10 hammers."))
                with self.assertLogs("chat.agent", "WARNING"):
                    answer, interaction_id = agent.run_agent("How many?", "expired-chat")

                self.assertIn("10 hammers.", answer)
                self.assertIn("this is a new chat", answer)
                self.assertEqual(interaction_id, "reply-2")
                self.assertEqual(
                    [r["previous_interaction_id"] for r in gemini.requests],
                    ["expired-chat", None],
                )

    def test_temporary_errors_do_not_drop_the_conversation(self):
        for error in (GeminiError(408), TimeoutError()):
            with self.subTest(error=error):
                gemini = self.use_gemini(error)
                with self.assertRaises(type(error)):
                    agent.run_agent("How many?", "earlier-chat")
                self.assertEqual(len(gemini.requests), 1)

    def test_error_in_a_new_conversation_is_not_retried(self):
        gemini = self.use_gemini(GeminiError(400))
        with self.assertRaises(GeminiError):
            agent.run_agent("How many?")
        self.assertEqual(len(gemini.requests), 1)

    def test_stuck_after_a_rejected_conversation_does_not_return_its_id(self):
        self.use_gemini(
            GeminiError(404), *[tool_reply(tool_call("list_items")) for _ in range(6)]
        )
        with self.assertLogs("chat.agent", "WARNING"):
            _, interaction_id = agent.run_agent("List everything", "expired-chat")
        self.assertIsNone(interaction_id)

    # Reply without an answer

    def test_reply_without_an_answer_is_explained(self):
        for reply in (
            text_reply("", "incomplete"),
            text_reply(None),
            text_reply("half an ans", "failed"),
        ):
            with self.subTest(reply=reply):
                self.use_gemini(reply)
                with self.assertLogs("chat.agent", "ERROR"):
                    result = agent.run_agent("Hello", "earlier-chat")
                self.assertEqual(
                    result, ("I didn't get an answer. Please try again.", "earlier-chat")
                )

    def test_reply_without_an_answer_after_a_change_says_what_changed(self):
        self.use_gemini(
            tool_reply(tool_call("remove_stock", name="Hammer", quantity=4)),
            text_reply("", "incomplete"),
        )
        with self.assertLogs("chat.agent", "ERROR"):
            answer, _ = agent.run_agent("Remove 4 hammers")
        self.assertIn("Removed. Hammer: 6 in stock.", answer)

    # What Gemini is told

    def test_internal_error_details_are_not_sent_to_gemini(self):
        def broken_tool():
            raise RuntimeError("secret-detail")

        gemini = self.use_gemini(tool_reply(tool_call("list_items")), text_reply("Sorry."))
        with (
            patch.dict(agent.TOOL_FUNCTIONS, {"list_items": broken_tool}),
            self.assertLogs("chat.agent", "ERROR") as logs,
        ):
            agent.run_agent("List everything")

        sent = gemini.requests[1]["input"][0]["result"][0]["text"]
        self.assertIn("list_items", sent)
        self.assertNotIn("secret-detail", sent)
        self.assertIn("secret-detail", logs.output[0])

    def test_prompt_says_never_to_assume_a_vat_rate(self):
        self.assertIn("Never assume a rate", agent.SYSTEM_PROMPT)
        self.assertIn("say that VAT is not included", agent.SYSTEM_PROMPT)


class TimeoutTests(SimpleTestCase):
    def test_request_that_is_never_answered_fails(self):
        """A real request to a local server that accepts it and stays silent."""
        self.assertEqual(agent.client._api_client._http_options.timeout, 60_000)

        with socket.create_server(("127.0.0.1", 0)) as silent_server:
            port = silent_server.getsockname()[1]
            silent = agent.genai.Client(
                api_key="dummy-key-for-tests",
                http_options={
                    "base_url": f"http://127.0.0.1:{port}",
                    "timeout": 200,
                    "retry_options": {"attempts": 0},
                },
            )
            with patch.object(agent, "client", silent):
                with self.assertRaisesRegex(Exception, "timed out"):
                    agent.run_agent("Hello")


class LibraryRetryTests(SimpleTestCase):
    def test_library_does_not_add_its_own_retries(self):
        """The real Gemini library, against a local server that is always busy."""
        requests = []

        class BusyServer(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                requests.append(self.path)
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), BusyServer)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)

        options = agent.client._api_client._http_options
        busy = agent.genai.Client(
            api_key="dummy-key-for-tests",
            http_options={
                "base_url": f"http://127.0.0.1:{server.server_port}",
                "timeout": 5_000,
                "retry_options": options.retry_options,
            },
        )
        with (
            patch.object(agent, "client", busy),
            patch.object(agent, "sleep"),
            self.assertLogs("chat.agent", "WARNING"),
            self.assertRaises(agent.GeminiBusy),
        ):
            agent.run_agent("Hello")
        self.assertEqual(len(requests), 5)  # one request and four retries
