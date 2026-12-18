"""Server-side encryption helpers for stored audio uploads and export archives."""

from __future__ import annotations

import base64
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import JWT_SECRET, STORAGE_ENCRYPTION_ENABLED, STORAGE_ENCRYPTION_KEY
from .security import DEV_JWT_SECRET

_MAGIC_HEADER = b"MEMOENC1"
_SECRET_PREFIX = "MEMOKEY1:"
_NONCE_BYTES = 12


def storage_encryption_active() -> bool:
    return STORAGE_ENCRYPTION_ENABLED


def _encryption_key_bytes() -> bytes:
    raw = STORAGE_ENCRYPTION_KEY.strip() or JWT_SECRET.strip() or DEV_JWT_SECRET
    return hashlib.sha256(f"memo-storage:{raw}".encode("utf-8")).digest()


def encrypt_bytes(data: bytes) -> bytes:
    """Encrypt raw bytes using AES-256-GCM with a versioned magic header."""
    if not STORAGE_ENCRYPTION_ENABLED:
        return data
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(_encryption_key_bytes()).encrypt(nonce, data, _MAGIC_HEADER)
    return _MAGIC_HEADER + nonce + ciphertext


def decrypt_bytes(data: bytes) -> bytes:
    """Decrypt bytes if encrypted with MEMOENC1, otherwise return plaintext bytes unchanged."""
    if not data.startswith(_MAGIC_HEADER):
        return data
    if len(data) <= len(_MAGIC_HEADER) + _NONCE_BYTES:
        raise ValueError("Encrypted storage payload is truncated or invalid.")
    nonce_start = len(_MAGIC_HEADER)
    nonce = data[nonce_start : nonce_start + _NONCE_BYTES]
    ciphertext = data[nonce_start + _NONCE_BYTES :]
    return AESGCM(_encryption_key_bytes()).decrypt(nonce, ciphertext, _MAGIC_HEADER)


def encrypt_secret(value: str) -> str:
    """Always encrypt sensitive strings (e.g., per-user API keys) at rest using AES-256-GCM."""
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(_encryption_key_bytes()).encrypt(nonce, value.encode("utf-8"), b"MEMOKEY1")
    token = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
    return f"{_SECRET_PREFIX}{token}"


def decrypt_secret(token: str) -> str:
    """Decrypt a secret encrypted with encrypt_secret."""
    if not token.startswith(_SECRET_PREFIX):
        return token
    raw = base64.urlsafe_b64decode(token[len(_SECRET_PREFIX) :].encode("ascii"))
    if len(raw) <= _NONCE_BYTES:
        raise ValueError("Encrypted secret payload is invalid.")
    nonce = raw[:_NONCE_BYTES]
    ciphertext = raw[_NONCE_BYTES:]
    return AESGCM(_encryption_key_bytes()).decrypt(nonce, ciphertext, b"MEMOKEY1").decode("utf-8")


def mask_api_key(value: str) -> str:
    """Return a non-sensitive display hint for a stored API key."""
    cleaned = value.strip()
    if not cleaned:
        return ""
    suffix = cleaned[-4:] if len(cleaned) >= 4 else cleaned
    return f"••••{suffix}"


def write_encrypted_file(path: Path, data: bytes) -> None:
    """Atomically write bytes to disk, encrypting when server-side encryption is active."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encrypt_bytes(data)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(path)


def read_decrypted_file(path: Path) -> bytes:
    """Read a stored file and decrypt it transparently when encrypted."""
    return decrypt_bytes(path.read_bytes())


@contextmanager
def decrypted_file_path(path: Path) -> Iterator[Path]:
    """Yield a readable plaintext file path, decrypting into a temporary file if needed."""
    raw = path.read_bytes()
    if not raw.startswith(_MAGIC_HEADER):
        yield path
        return
    plaintext = decrypt_bytes(raw)
    with TemporaryDirectory(prefix="memo-dec-") as tmp_dir:
        decrypted_path = Path(tmp_dir) / path.name
        decrypted_path.write_bytes(plaintext)
        yield decrypted_path
