import base64
import hashlib
import hmac
import json
import secrets
import time
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .config import ACCESS_TOKEN_MINUTES, APP_ENV, JWT_SECRET
from ..infrastructure.database.models import TokenSession, User
from ..infrastructure.database.session import get_db

bearer = HTTPBearer(auto_error=False)
PBKDF2_ITERATIONS = 390_000
DEV_JWT_SECRET = "local-development-secret-change-before-deploy"


class AuthenticationError(ValueError):
    pass


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${_b64(salt)}${_b64(derived)}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iterations, salt_text, expected = stored_hash.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        derived = hashlib.pbkdf2_hmac("sha256", password.encode(), _unb64(salt_text), int(iterations))
        return hmac.compare_digest(_b64(derived), expected)
    except (ValueError, TypeError):
        return False


def create_access_token(user_id: str, db: Session) -> str:
    secret = _secret()
    now = int(time.time())
    token_id = str(uuid4())
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64(
        json.dumps(
            {"sub": user_id, "jti": token_id, "iat": now, "exp": now + ACCESS_TOKEN_MINUTES * 60},
            separators=(",", ":"),
        ).encode()
    )
    signature = hmac.new(secret.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    db.add(
        TokenSession(
            id=token_id,
            user_id=user_id,
            expires_at=datetime.fromtimestamp(now + ACCESS_TOKEN_MINUTES * 60, timezone.utc),
        )
    )
    db.commit()
    return f"{header}.{payload}.{_b64(signature)}"


def _secret() -> str:
    if JWT_SECRET:
        if APP_ENV != "development" and len(JWT_SECRET) < 32:
            raise RuntimeError("JWT_SECRET must be at least 32 characters outside development.")
        return JWT_SECRET
    if APP_ENV == "development":
        return DEV_JWT_SECRET
    raise RuntimeError("JWT_SECRET must be set outside development.")


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def decode_access_token(token: str) -> dict[str, str]:
    try:
        header, payload, signature = token.split(".")
        if json.loads(_unb64(header)).get("alg") != "HS256":
            raise AuthenticationError("Unsupported bearer token algorithm.")
        expected = hmac.new(_secret().encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(_unb64(signature), expected):
            raise AuthenticationError("Invalid bearer token.")
        claims = json.loads(_unb64(payload))
        if claims.get("exp", 0) <= int(time.time()) or not claims.get("sub") or not claims.get("jti"):
            raise AuthenticationError("Bearer token expired or invalid.")
        return {"sub": str(claims["sub"]), "jti": str(claims["jti"])}
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise AuthenticationError("Invalid bearer token.") from error


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "AUTHENTICATION_FAILED", "message": "A bearer token is required."})
    try:
        claims = decode_access_token(credentials.credentials)
    except AuthenticationError as error:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "AUTHENTICATION_FAILED", "message": str(error)}) from error
    session = db.get(TokenSession, claims["jti"])
    now = datetime.now(timezone.utc)
    expires_at = session.expires_at if session else None
    if expires_at and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if session is None or session.user_id != claims["sub"] or session.revoked_at is not None or expires_at <= now:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "AUTHENTICATION_FAILED", "message": "The user session has expired or been revoked."})
    user = db.get(User, claims["sub"])
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "AUTHENTICATION_FAILED", "message": "The user session is no longer valid."})
    return user

