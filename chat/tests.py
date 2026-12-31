"""Tests for the inventory tools in chat/tools.py.

Run with:  python manage.py test
"""
import os

# The test command loads chat/agent.py, which creates a Gemini client on import.
# Replace any real key so that nothing here could ever use it. No request is made.
os.environ["GEMINI_API_KEY"] = "dummy-key-for-tests"

from decimal import Decimal
from unittest.mock import patch

from django.test import TestCase

from . import tools
from .models import Item
from .tools import add_item, check_stock, delete_item, list_items, remove_stock


def change_after_lookup(**changes):
    """Another request changes the item just after a tool has looked it up."""
    real_find_item = tools.find_item

    def find_item(name):
        item = real_find_item(name)
        Item.objects.filter(pk=item.pk).update(**changes)
        return item

    return patch.object(tools, "find_item", find_item)


class ToolTestCase(TestCase):
    """Every test starts with one item: 10 hammers at 12.50."""

    def setUp(self):
        Item.objects.create(name="Hammer", quantity=10, price=Decimal("12.50"))

    def assertInventory(self, *expected):
        """The database holds exactly these (name, quantity, price) rows."""
        rows = Item.objects.values_list("name", "quantity", "price")
        self.assertCountEqual(rows, [(n, q, Decimal(p)) for n, q, p in expected])

    def assertRejected(self, result):
        """The tool returned an error and left the database as setUp made it."""
        self.assertInventory(("Hammer", 10, "12.50"))
        self.assertIn("error", result)

    def assertUnknownItem(self, result, name):
        self.assertRejected(result)
        self.assertIn(name, result["error"])


class CheckStockTests(ToolTestCase):
    def test_returns_name_quantity_and_price(self):
        self.assertEqual(
            check_stock("Hammer"), {"name": "Hammer", "quantity": 10, "price": 12.5}
        )

    def test_price_is_a_float(self):
        # Decimal would break json.dumps in the agent.
        self.assertIsInstance(check_stock("Hammer")["price"], float)

    def test_ignores_letter_case(self):
        self.assertEqual(check_stock("hAMMER")["name"], "Hammer")

    def test_item_with_zero_stock_is_still_found(self):
        Item.objects.create(name="Drill", quantity=0, price=45)
        self.assertEqual(
            check_stock("Drill"), {"name": "Drill", "quantity": 0, "price": 45.0}
        )

    def test_ignores_spaces_around_the_name(self):
        self.assertEqual(check_stock(" Hammer ")["name"], "Hammer")

    def test_unknown_item_returns_error(self):
        self.assertUnknownItem(check_stock("Saw"), "Saw")


class ListItemsTests(ToolTestCase):
    def test_empty_inventory(self):
        Item.objects.all().delete()
        self.assertEqual(list_items(), {"items": []})

    def test_returns_every_item_with_all_fields(self):
        Item.objects.create(name="Drill", quantity=0, price=45)
        self.assertCountEqual(
            list_items()["items"],
            [
                {"name": "Hammer", "quantity": 10, "price": 12.5},
                {"name": "Drill", "quantity": 0, "price": 45.0},
            ],
        )


class AddItemTests(ToolTestCase):
    def test_creates_new_item_with_price(self):
        self.assertEqual(
            add_item("Drill", 20, 45.5),
            {"name": "Drill", "quantity": 20, "price": 45.5, "created": True},
        )
        self.assertInventory(("Hammer", 10, "12.50"), ("Drill", 20, "45.50"))

    def test_creates_new_item_without_price_at_zero(self):
        self.assertEqual(
            add_item("Drill", 20),
            {"name": "Drill", "quantity": 20, "price": 0.0, "created": True},
        )
        self.assertInventory(("Hammer", 10, "12.50"), ("Drill", 20, "0"))

    def test_restock_adds_quantity_and_keeps_price(self):
        self.assertEqual(
            add_item("Hammer", 5),
            {"name": "Hammer", "quantity": 15, "price": 12.5, "created": False},
        )
        self.assertInventory(("Hammer", 15, "12.50"))

    def test_restock_with_price_updates_price(self):
        self.assertEqual(add_item("Hammer", 5, 14.25)["price"], 14.25)
        self.assertInventory(("Hammer", 15, "14.25"))

    def test_restock_ignores_letter_case_and_makes_no_duplicate(self):
        self.assertFalse(add_item("hammer", 5)["created"])
        self.assertInventory(("Hammer", 15, "12.50"))

    def test_price_of_zero_is_allowed_for_new_item(self):
        self.assertEqual(
            add_item("Drill", 3, 0),
            {"name": "Drill", "quantity": 3, "price": 0.0, "created": True},
        )
        self.assertInventory(("Hammer", 10, "12.50"), ("Drill", 3, "0"))

    def test_price_of_zero_is_allowed_for_existing_item(self):
        self.assertEqual(add_item("Hammer", 5, 0)["price"], 0.0)
        self.assertInventory(("Hammer", 15, "0"))

    def test_zero_quantity_is_rejected_for_new_item(self):
        self.assertRejected(add_item("Drill", 0))

    def test_zero_quantity_is_rejected_for_existing_item(self):
        self.assertRejected(add_item("Hammer", 0))

    def test_negative_quantity_is_rejected_for_new_item(self):
        self.assertRejected(add_item("Drill", -5))

    def test_negative_quantity_is_rejected_for_existing_item(self):
        self.assertRejected(add_item("Hammer", -5))

    def test_negative_price_is_rejected_for_new_item(self):
        self.assertRejected(add_item("Drill", 3, -5))

    def test_negative_price_is_rejected_for_existing_item(self):
        self.assertRejected(add_item("Hammer", 3, -5))

    def test_empty_name_is_rejected(self):
        self.assertRejected(add_item("", 3, 5))

    def test_spaces_only_name_is_rejected(self):
        self.assertRejected(add_item("   ", 3, 5))

    def test_spaces_around_the_name_do_not_make_a_new_item(self):
        self.assertFalse(add_item(" Hammer ", 5)["created"])
        self.assertInventory(("Hammer", 15, "12.50"))

    def test_new_item_is_saved_without_spaces_around_the_name(self):
        self.assertEqual(add_item(" Drill ", 3)["name"], "Drill")
        self.assertInventory(("Hammer", 10, "12.50"), ("Drill", 3, "0"))

    def test_change_made_at_the_same_time_is_kept(self):
        with change_after_lookup(quantity=4):
            self.assertEqual(add_item("Hammer", 5)["quantity"], 9)
        self.assertInventory(("Hammer", 9, "12.50"))

    def test_reported_price_is_the_saved_price(self):
        self.assertEqual(add_item("Drill", 3, 12.349)["price"], 12.35)
        self.assertEqual(add_item("Hammer", 5, 9.999)["price"], 10.0)
        self.assertInventory(("Hammer", 15, "10.00"), ("Drill", 3, "12.35"))

    def test_impossible_prices_are_rejected(self):
        for price in (float("nan"), float("inf"), 100_000_000, "cheap"):
            with self.subTest(price=price):
                self.assertRejected(add_item("Hammer", 3, price))

    def test_whole_number_written_as_a_decimal_is_accepted(self):
        self.assertEqual(add_item("Hammer", 5.0)["quantity"], 15)

    def test_impossible_quantities_are_rejected(self):
        for quantity in (0.5, 2.5, float("nan"), float("inf"), "five", None, True, 10**19):
            with self.subTest(quantity=quantity):
                self.assertRejected(add_item("Hammer", quantity))


class RemoveStockTests(ToolTestCase):
    def test_lowers_quantity_and_keeps_price(self):
        self.assertEqual(remove_stock("Hammer", 4), {"name": "Hammer", "quantity": 6})
        self.assertInventory(("Hammer", 6, "12.50"))

    def test_ignores_letter_case(self):
        self.assertEqual(remove_stock("HAMMER", 4), {"name": "Hammer", "quantity": 6})
        self.assertInventory(("Hammer", 6, "12.50"))

    def test_removing_all_stock_keeps_the_item_at_zero(self):
        self.assertEqual(remove_stock("Hammer", 10), {"name": "Hammer", "quantity": 0})
        self.assertInventory(("Hammer", 0, "12.50"))

    def test_removing_more_than_in_stock_is_rejected(self):
        result = remove_stock("Hammer", 11)
        self.assertRejected(result)
        self.assertEqual(result["name"], "Hammer")
        self.assertEqual(result["quantity"], 10)

    def test_removing_from_item_with_zero_stock_is_rejected(self):
        Item.objects.filter(name="Hammer").update(quantity=0)
        self.assertIn("error", remove_stock("Hammer", 1))
        self.assertInventory(("Hammer", 0, "12.50"))

    def test_unknown_item_returns_error(self):
        self.assertUnknownItem(remove_stock("Saw", 1), "Saw")

    def test_zero_quantity_is_rejected(self):
        self.assertRejected(remove_stock("Hammer", 0))

    def test_negative_quantity_is_rejected(self):
        self.assertRejected(remove_stock("Hammer", -5))

    def test_fractional_quantity_is_rejected(self):
        self.assertRejected(remove_stock("Hammer", 2.5))

    def test_ignores_spaces_around_the_name(self):
        self.assertEqual(remove_stock(" Hammer ", 4), {"name": "Hammer", "quantity": 6})

    def test_change_made_at_the_same_time_is_kept(self):
        with change_after_lookup(quantity=7):
            self.assertEqual(remove_stock("Hammer", 5)["quantity"], 2)
        self.assertInventory(("Hammer", 2, "12.50"))

    def test_stock_used_up_at_the_same_time_is_not_removed_twice(self):
        with change_after_lookup(quantity=4):
            result = remove_stock("Hammer", 6)
        self.assertIn("Only 4 in stock", result["error"])
        self.assertInventory(("Hammer", 4, "12.50"))


class DeleteItemTests(ToolTestCase):
    def test_deletes_only_the_named_item(self):
        Item.objects.create(name="Drill", quantity=3, price=45)
        self.assertEqual(delete_item("Drill"), {"deleted": "Drill"})
        self.assertInventory(("Hammer", 10, "12.50"))

    def test_ignores_letter_case(self):
        self.assertNotIn("error", delete_item("hammer"))
        self.assertInventory()

    def test_ignores_spaces_around_the_name(self):
        self.assertNotIn("error", delete_item(" Hammer "))
        self.assertInventory()

    def test_unknown_item_returns_error(self):
        self.assertUnknownItem(delete_item("Saw"), "Saw")

    def test_deleting_twice_returns_error_the_second_time(self):
        delete_item("Hammer")
        self.assertIn("error", delete_item("Hammer"))
        self.assertInventory()
