"""Tests for the security settings and for what users see when something fails.

Run with:  python manage.py test
"""
import os

# The views load chat/agent.py, which creates a Gemini client on import.
# Replace any real key so that nothing here could ever use it. No request is made.
os.environ["GEMINI_API_KEY"] = "dummy-key-for-tests"

import re
import runpy
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import Client, SimpleTestCase, TestCase, override_settings

from .agent import FailedAfterChange, GeminiBusy

SETTINGS_FILE = Path(settings.BASE_DIR) / "config" / "settings.py"


def load_settings(**env):
    """Run settings.py with only these DJANGO_* variables, ignoring any .env file."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("DJANGO_")}
    with (
        patch.dict(os.environ, {**clean, **env}, clear=True),
        patch("dotenv.load_dotenv"),
    ):
        return runpy.run_path(str(SETTINGS_FILE))


class SecretKeyTests(SimpleTestCase):
    def test_no_key_is_written_in_the_settings_file(self):
        self.assertNotIn("django-insecure", SETTINGS_FILE.read_text())

    def test_default_is_long_and_different_at_each_start(self):
        first = load_settings()["SECRET_KEY"]
        self.assertGreaterEqual(len(first), 50)
        self.assertNotEqual(first, load_settings()["SECRET_KEY"])

    def test_is_read_from_the_environment(self):
        self.assertEqual(
            load_settings(DJANGO_SECRET_KEY="my-key")["SECRET_KEY"], "my-key"
        )

    def test_empty_value_falls_back_to_a_random_key(self):
        self.assertGreaterEqual(len(load_settings(DJANGO_SECRET_KEY="")["SECRET_KEY"]), 50)


class DebugTests(SimpleTestCase):
    def test_is_off_by_default(self):
        self.assertIs(load_settings()["DEBUG"], False)

    def test_can_be_turned_on(self):
        for value in ("1", "true", "True", "yes", "on"):
            with self.subTest(value=value):
                self.assertIs(load_settings(DJANGO_DEBUG=value)["DEBUG"], True)

    def test_anything_else_leaves_it_off(self):
        for value in ("", "0", "false", "False", "no", "off", "ture"):
            with self.subTest(value=value):
                self.assertIs(load_settings(DJANGO_DEBUG=value)["DEBUG"], False)


class AllowedHostsTests(TestCase):
    LOCAL = ["localhost", "127.0.0.1", "[::1]"]

    def test_default_is_this_machine_only(self):
        self.assertEqual(load_settings()["ALLOWED_HOSTS"], self.LOCAL)

    def test_empty_value_falls_back_to_the_default(self):
        self.assertEqual(
            load_settings(DJANGO_ALLOWED_HOSTS=" , ")["ALLOWED_HOSTS"], self.LOCAL
        )

    def test_is_read_as_a_comma_separated_list(self):
        self.assertEqual(
            load_settings(DJANGO_ALLOWED_HOSTS="a.com, b.com,")["ALLOWED_HOSTS"],
            ["a.com", "b.com"],
        )

    def test_only_allowed_hosts_get_an_answer(self):
        with override_settings(ALLOWED_HOSTS=load_settings()["ALLOWED_HOSTS"]):
            for host in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000"):
                with self.subTest(host=host):
                    self.assertEqual(self.client.get("/", headers={"host": host}).status_code, 200)
            with self.assertLogs("django.security.DisallowedHost", "ERROR"):
                response = self.client.get("/", headers={"host": "evil.example"})
            self.assertEqual(response.status_code, 400)


class ChatErrorTests(TestCase):
    def test_user_sees_a_general_message_and_the_log_gets_the_details(self):
        with (
            patch("chat.views.run_agent", side_effect=RuntimeError("secret-detail")),
            self.assertLogs("chat.views", "ERROR") as logs,
        ):
            response = self.client.post("/", {"message": "hello"}, follow=True)

        self.assertContains(response, "Something went wrong. Please try again.")
        self.assertNotContains(response, "secret-detail")
        self.assertNotIn("secret-detail", str(self.client.session["history"]))
        self.assertIn("secret-detail", logs.output[0])

    def test_normal_answer_is_still_shown(self):
        with patch("chat.views.run_agent", return_value=("10 hammers", "id-1")):
            response = self.client.post("/", {"message": "hello"}, follow=True)
        self.assertContains(response, "10 hammers")


    def test_user_is_told_what_changed_if_the_agent_failed_afterwards(self):
        error = FailedAfterChange("Added. Hammer: 10 in stock.")
        with (
            patch("chat.views.run_agent", side_effect=error),
            self.assertLogs("chat.views", "ERROR"),
        ):
            response = self.client.post("/", {"message": "hello"}, follow=True)
        self.assertContains(response, "Added. Hammer: 10 in stock.")
        self.assertNotContains(response, "Something went wrong")
        self.assertNotContains(response, "may already have been applied")

    def test_busy_gemini_is_explained_and_the_conversation_is_kept(self):
        with patch("chat.views.run_agent", return_value=("10 hammers", "id-1")):
            self.client.post("/", {"message": "hello"})
        with (
            patch("chat.views.run_agent", side_effect=GeminiBusy),
            self.assertLogs("chat.views", "ERROR"),
        ):
            response = self.client.post("/", {"message": "and now?"}, follow=True)
        self.assertContains(
            response,
            "Gemini is busy right now. Nothing was changed. Please try again in a minute.",
        )
        self.assertContains(response, "10 hammers")
        self.assertEqual(self.client.session["interaction_id"], "id-1")


class StartOverTests(TestCase):
    def setUp(self):
        admin = get_user_model().objects.create_superuser("admin", password="pw")
        self.client.force_login(admin)
        with patch("chat.views.run_agent", return_value=("10 hammers", "id-1")):
            self.client.post("/", {"message": "hello"})

    def test_clears_the_chat_but_keeps_the_admin_login(self):
        self.assertRedirects(self.client.post("/reset/"), "/")
        self.assertNotIn("history", self.client.session)
        self.assertNotIn("interaction_id", self.client.session)
        self.assertEqual(self.client.get("/admin/").status_code, 200)

    def test_opening_the_link_does_nothing(self):
        self.assertEqual(self.client.get("/reset/").status_code, 405)
        self.assertIn("history", self.client.session)

    def test_another_site_cannot_trigger_it(self):
        strict = Client(enforce_csrf_checks=True)
        strict.cookies = self.client.cookies
        self.assertEqual(strict.post("/reset/").status_code, 403)
        self.assertIn("history", self.client.session)

    def test_page_has_a_button_for_it(self):
        self.assertContains(self.client.get("/"), '<form method="post" action="/reset/">')


class AdminStylingTests(TestCase):
    def test_admin_styles_are_served_with_debug_off(self):
        self.assertIs(settings.DEBUG, False)
        page = self.client.get("/admin/login/")
        self.assertEqual(page.status_code, 200)

        files = re.findall(r'(?:href|src)="(/static/[^"]+)"', page.text)
        self.assertIn("/static/admin/css/base.css", files)
        for url in files:
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.getvalue())
