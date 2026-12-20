# pipeline/auth.py
"""Account sign-up and login. Passwords are never stored or compared in plain
text — each is stretched with PBKDF2-HMAC-SHA256 over a random per-user salt
(the same construction bcrypt/scrypt are built on), so a leaked database
still doesn't hand out usable passwords."""
import hashlib
import secrets

from sqlalchemy.exc import IntegrityError

from db.models import User

PBKDF2_ITERATIONS = 260_000
HASH_ALGORITHM = "sha256"
MIN_PASSWORD_LENGTH = 8


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac(
        HASH_ALGORITHM, password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS
    )
    return salt, derived.hex()


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    _, derived_hash = hash_password(password, salt=salt)
    return secrets.compare_digest(derived_hash, expected_hash)


def sign_up(email: str, password: str, business_name: str, session) -> User:
    email = email.strip().lower()
    business_name = business_name.strip()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Enter a valid email address.")
    if not business_name:
        raise ValueError("Enter your business name.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if session.query(User).filter_by(email=email).first() is not None:
        raise ValueError("An account with this email already exists.")

    salt, password_hash = hash_password(password)
    user = User(email=email, business_name=business_name, salt=salt, password_hash=password_hash)
    session.add(user)
    try:
        session.commit()
    except IntegrityError:  # the same email signed up a moment ago, after the check above
        session.rollback()
        raise ValueError("An account with this email already exists.") from None
    return user


def log_in(email: str, password: str, session) -> User | None:
    email = email.strip().lower()
    user = session.query(User).filter_by(email=email).first()
    if user is None:
        return None
    if not verify_password(password, user.salt, user.password_hash):
        return None
    return user
