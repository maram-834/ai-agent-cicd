from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from django.db.models import F

from .models import Item

MAX_QUANTITY = 2_147_483_647  # the largest IntegerField value safe in every database
MAX_PRICE = Decimal("99999999.99")  # the largest value Item.price can hold


def find_item(name):
    return Item.objects.filter(name__iexact=name.strip()).first()


def not_found(name):
    return {"error": f"No item named '{name}' exists in the inventory."}


def read_quantity(value):
    """Return (whole number, None), or (None, error message)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        return None, f"Quantity must be a whole number, not {value}."
    if value <= 0:
        return None, f"Quantity must be positive, not {value}."
    if value > MAX_QUANTITY:
        return None, f"Quantity cannot be more than {MAX_QUANTITY}."
    return value, None


def read_price(value):
    """Return (price rounded to cents, None), or (None, error message)."""
    try:
        price = Decimal(str(value))
    except InvalidOperation:
        return None, f"Price must be a number, not {value}."
    if not price.is_finite():
        return None, f"Price must be a number, not {value}."
    if price < 0:
        return None, f"Price cannot be negative, but {value} is."
    if price > MAX_PRICE:
        return None, f"Price cannot be more than {MAX_PRICE}."
    return price.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), None


def check_stock(name):
    item = find_item(name)
    if item is None:
        return not_found(name)
    return {"name": item.name, "quantity": item.quantity, "price": float(item.price)}


def list_items():
    items = Item.objects.all()
    return {"items": [{"name": i.name, "quantity": i.quantity, "price": float(i.price)} for i in items]}


def add_item(name, quantity, price=None):
    name = name.strip()
    if not name:
        return {"error": "Item name cannot be empty."}
    quantity, error = read_quantity(quantity)
    if error is None and price is not None:
        price, error = read_price(price)
    if error is not None:
        return {"error": error}

    item = find_item(name)
    created = item is None
    if created:
        item = Item.objects.create(name=name, quantity=quantity, price=price or 0)
    else:
        # The database does the sum, so changes made at the same time all count.
        changes = {"quantity": F("quantity") + quantity}
        if price is not None:
            changes["price"] = price
        if not Item.objects.filter(pk=item.pk).update(**changes):
            return not_found(name)
        item.refresh_from_db()
    return {"name": item.name, "quantity": item.quantity, "price": float(item.price), "created": created}


def remove_stock(name, quantity):
    """Take a quantity out of stock."""
    quantity, error = read_quantity(quantity)
    if error is not None:
        return {"error": error}
    item = find_item(name)
    if item is None:
        return not_found(name)
    # Check and subtract in one step, so two removals can't both use the same stock.
    removed = Item.objects.filter(pk=item.pk, quantity__gte=quantity).update(
        quantity=F("quantity") - quantity
    )
    item = Item.objects.filter(pk=item.pk).first()
    if removed:
        # The item can only be missing here if it was deleted a moment later.
        return {"name": item.name, "quantity": item.quantity} if item else {"name": name, "quantity": 0}
    if item is None:
        return not_found(name)
    return {
        "error": f"Cannot remove {quantity}. Only {item.quantity} in stock.",
        "name": item.name,
        "quantity": item.quantity,
    }


def delete_item(name):
    """Remove an item from the inventory entirely."""
    item = find_item(name)
    if item is None:
        return not_found(name)
    item.delete()
    return {"deleted": item.name}


TOOL_DECLARATIONS = [
    {
        "type": "function",
        "name": "check_stock",
        "description": "Look up the current quantity of a single item in the inventory. Use this whenever the user asks whether something is in stock or how many there are.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the item, e.g. 'Hammer'.",
                },
            },
            "required": ["name"],
        },
    },
    {
        "type": "function",
        "name": "list_items",
        "description": "Return every item in the inventory with its quantity. Use this when the user asks what is in stock generally, or asks for a list, rather than about one specific item.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "add_item",
        "description": "Add stock to the inventory. If the item does not exist it is created; if it already exists the quantity is added to the existing total. Use this for restocking and for new deliveries.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the item, e.g. 'Hammer'.",
                },
                "quantity": {
                    "type": "integer",
                    "description": "How many units to add. Must be positive.",
                },
                "price": {                                      
                "type": "number",
                "description": "Unit price of the item.",
            },
            },
            "required": ["name", "quantity"],
        },
    },
    {
        "type": "function",
        "name": "remove_stock",
        "description": "Reduce the quantity of an existing item. Use this when items are sold, shipped or used. This does NOT delete the item; it only lowers the number.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the item, e.g. 'Hammer'.",
                },
                "quantity": {
                    "type": "integer",
                    "description": "How many units to remove. Must be positive.",
                },
            },
            "required": ["name", "quantity"],
        },
    },
    {
        "type": "function",
        "name": "delete_item",
        "description": "Permanently remove an item and its record from the inventory entirely. This is destructive. Only use it when the user clearly wants the item gone, not when they want to reduce its quantity.",
        "parameters": {
            "type": "object",
            "properties": {

                "name": {
                    "type": "string",
                    "description": "The name of the item to delete.",
                },
            },
            "required": ["name"],
        },
    },
]

TOOL_FUNCTIONS = {
    "check_stock": check_stock,
    "list_items": list_items,
    "add_item": add_item,
    "remove_stock": remove_stock,
    "delete_item": delete_item,
}
