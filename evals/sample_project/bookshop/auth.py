"""Passwords are stored as salted PBKDF2 hashes, never as plain text."""
import hashlib
import hmac
import os

ITERATIONS = 310_000


def hash_password(password, salt=None):
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return salt, digest


def check_password(password, salt, digest):
    return hmac.compare_digest(hash_password(password, salt)[1], digest)
