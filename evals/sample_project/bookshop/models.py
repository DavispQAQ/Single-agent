from dataclasses import dataclass


@dataclass
class Book:
    isbn: str
    title: str
    price: float  # in dollars
