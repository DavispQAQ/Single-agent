from .config import DISCOUNT_CODES, MAX_CART_ITEMS


class CartFullError(Exception):
    pass


class Cart:
    def __init__(self):
        self.items = {}  # isbn -> (book, quantity)

    def add(self, book, quantity=1):
        if self.count() + quantity > MAX_CART_ITEMS:
            raise CartFullError(f"a cart holds at most {MAX_CART_ITEMS} books")
        _, current = self.items.get(book.isbn, (book, 0))
        self.items[book.isbn] = (book, current + quantity)

    def count(self):
        return sum(quantity for _, quantity in self.items.values())

    def total(self, discount_code=None):
        subtotal = sum(book.price * quantity for book, quantity in self.items.values())
        discount = DISCOUNT_CODES.get(discount_code, 0)
        return round(subtotal * (1 - discount), 2)
