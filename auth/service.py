"""
Auth0 OIDC identity validation, PostgreSQL user resolution, and server-side RBAC guards.

Security invariants:
- Never reads identity, roles, or ownership from browser-editable state or client tokens.
- Never stores ID tokens, access tokens, client secrets, or DB credentials in session state or logs.
- Always resolves `role`, `plan_tier`, `is_active`, and internal `user.id` UUID from PostgreSQL.
- Preserves `APP_STORAGE_MODE=local` without requiring OIDC login.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlparse

import streamlit as st
from sqlalchemy.orm import Session

from app_logging import get_logger
from db.config import get_db_session, is_postgres_mode
from db.models import User
from db.repositories import (
    InactiveUserError,
    get_or_provision_oidc_user,
    get_user_by_id,
    get_user_by_identity,
    revoke_user_sessions,
)

logger = get_logger("auth.service")

_AUTH_IDENTITY_SESSION_KEY = "_auth_identity_key"
TRUSTED_AUTH_PROVIDER = "auth0"


class AuthError(PermissionError):
    """Base authentication/authorization failure."""


class UnauthenticatedError(AuthError):
    """Raised when a user is not signed in."""


class OIDCValidationError(AuthError):
    """Raised when OIDC identity claims or Auth0 configuration are invalid."""


class AdminRequiredError(AuthError):
    """Raised when a non-admin user attempts an administrator action."""


@dataclass(frozen=True)
class AuthenticatedUser:
    """Immutable server-verified user context resolved from PostgreSQL."""

    id: uuid.UUID
    email: str
    full_name: str
    role: str
    plan_tier: str
    auth_provider: str
    external_subject: str
    is_active: bool
    email_verified: bool


def _read_mapping_safe(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read a key or attribute from AttrDict / UserInfoProxy / dict without touching tokens."""
    if obj is None or key == "tokens":
        return default
    try:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)
    except Exception:
        return default


def _normalize_https_origin(url: str | None) -> str | None:
    """
    Normalize an HTTPS issuer URL while preserving legitimate path segments
    and handling trailing slashes consistently. Rejects non-HTTPS URLs, embedded
    credentials, query parameters, fragments, or missing hosts.
    """
    if not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return None
    parsed = urlparse(raw)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None
    clean_path = (parsed.path or "").rstrip("/")
    return f"https://{parsed.netloc.lower()}{clean_path}"


def _normalize_issuer_from_metadata_url(metadata_url: str | None) -> str | None:
    """Derive normalized HTTPS OIDC issuer from `server_metadata_url`."""
    normalized = _normalize_https_origin(metadata_url)
    if not normalized:
        return None
    suffix = "/.well-known/openid-configuration"
    if not normalized.endswith(suffix):
        return None
    issuer = normalized[: -len(suffix)].rstrip("/")
    parsed = urlparse(issuer)
    if not parsed.netloc:
        return None
    return issuer


def get_configured_auth_settings() -> dict[str, Any]:
    """
    Inspect `[auth]` configuration presence and expected OIDC issuer without exposing secrets.
    """
    try:
        secrets_obj = st.secrets
        auth_cfg = secrets_obj.get("auth") if secrets_obj is not None else None
    except Exception:
        auth_cfg = None

    if not auth_cfg:
        return {
            "configured": False,
            "expected_issuer": None,
            "provider_name": "auth0",
        }

    metadata_url = _read_mapping_safe(auth_cfg, "server_metadata_url")
    client_id = _read_mapping_safe(auth_cfg, "client_id")
    redirect_uri = _read_mapping_safe(auth_cfg, "redirect_uri")
    provider_name = "auth0"

    if not metadata_url:
        auth0_sub = _read_mapping_safe(auth_cfg, "auth0")
        if auth0_sub:
            metadata_url = _read_mapping_safe(auth0_sub, "server_metadata_url")
            client_id = client_id or _read_mapping_safe(auth0_sub, "client_id")

    expected_issuer = _normalize_issuer_from_metadata_url(metadata_url)
    configured = bool(expected_issuer and isinstance(client_id, str) and client_id.strip() and redirect_uri)
    return {
        "configured": configured,
        "expected_issuer": expected_issuer,
        "provider_name": provider_name,
    }


def _read_streamlit_user_claims() -> dict[str, Any]:
    """
    Copy safe non-secret OIDC identity claims from `st.user` without touching `tokens`.
    """
    raw_user = getattr(st, "user", None)
    if raw_user is None:
        return {"is_logged_in": False}

    try:
        logged_in = bool(_read_mapping_safe(raw_user, "is_logged_in", False))
    except Exception:
        logged_in = False

    if not logged_in:
        return {"is_logged_in": False}

    safe_keys = (
        "is_logged_in",
        "iss",
        "sub",
        "email",
        "email_verified",
        "name",
        "nickname",
        "exp",
    )
    claims: dict[str, Any] = {}
    for key in safe_keys:
        val = _read_mapping_safe(raw_user, key, None)
        if val is not None:
            claims[key] = val
    return claims


def extract_and_validate_oidc_claims(
    raw_user: Mapping[str, Any] | None,
    *,
    expected_issuer: str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Validate OIDC claims from `st.user` (or mocked claims in tests).
    Fail-closed: always requires a valid HTTPS `expected_issuer` and validates
    logged-in status, HTTPS `iss`, non-empty `sub`, valid `email`, and non-expired `exp`.
    """
    if not raw_user or not bool(raw_user.get("is_logged_in")):
        raise UnauthenticatedError("Authentication is required.")

    normalized_expected = _normalize_https_origin(expected_issuer)
    if not normalized_expected:
        raise OIDCValidationError("Auth0 issuer configuration is missing or invalid.")

    raw_sub = raw_user.get("sub")
    if not isinstance(raw_sub, str) or not raw_sub.strip() or len(raw_sub.strip()) > 255:
        raise OIDCValidationError("Authenticated identity is missing a valid immutable 'sub' claim.")
    subject = raw_sub.strip()

    normalized_iss = _normalize_https_origin(raw_user.get("iss"))
    if not normalized_iss:
        raise OIDCValidationError("Identity issuer claim is missing or not a valid HTTPS origin.")

    if normalized_iss != normalized_expected:
        raise OIDCValidationError("Identity issuer does not match configured Auth0 domain.")

    if "exp" in raw_user and raw_user["exp"] is not None:
        exp_val = raw_user["exp"]
        if isinstance(exp_val, bool) or not isinstance(exp_val, (int, float)):
            raise OIDCValidationError("Identity expiration claim is invalid.")
        current_ts = float(now_ts if now_ts is not None else time.time())
        if current_ts >= float(exp_val):
            raise OIDCValidationError("Your login session has expired. Please sign in again.")

    raw_email = raw_user.get("email")
    if not isinstance(raw_email, str) or not raw_email.strip():
        raise OIDCValidationError("Authenticated identity is missing an email claim.")
    clean_email = raw_email.strip().lower()
    if (
        len(clean_email) > 255
        or any(ch.isspace() for ch in clean_email)
        or "@" not in clean_email
    ):
        raise OIDCValidationError("Authenticated identity email claim is invalid.")
    local_part, domain_part = clean_email.split("@", 1)
    if not local_part or "." not in domain_part or domain_part.startswith(".") or domain_part.endswith("."):
        raise OIDCValidationError("Authenticated identity email claim is invalid.")

    raw_verified = raw_user.get("email_verified", False)
    if not isinstance(raw_verified, bool):
        raise OIDCValidationError("Identity 'email_verified' claim must be a boolean.")

    # Always bind external identity namespace to the trusted server-side provider
    # configuration ("auth0"), never trusting any browser/token provider claim.
    auth_provider = TRUSTED_AUTH_PROVIDER

    raw_name = raw_user.get("name") or raw_user.get("nickname") or ""
    full_name = str(raw_name).strip()[:120] if raw_name is not None else ""

    return {
        "auth_provider": auth_provider,
        "external_subject": subject,
        "issuer": normalized_iss,
        "email": clean_email,
        "email_verified": raw_verified,
        "full_name": full_name,
    }


def _to_authenticated_user(user: User) -> AuthenticatedUser:
    return AuthenticatedUser(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        plan_tier=user.plan_tier,
        auth_provider=user.auth_provider or "auth0",
        external_subject=user.external_subject or "",
        is_active=bool(user.is_active),
        email_verified=bool(user.email_verified),
    )


def resolve_authenticated_user(
    session: Session | None = None,
    *,
    raw_user: Mapping[str, Any] | None = None,
    expected_issuer: str | None = None,
    now_ts: float | None = None,
) -> AuthenticatedUser:
    """
    Validate Auth0 issuer configuration + OIDC claims and resolve the PostgreSQL `User` row.
    """
    resolved_expected_issuer = expected_issuer
    if resolved_expected_issuer is None:
        settings = get_configured_auth_settings()
        if not settings.get("configured") or not settings.get("expected_issuer"):
            raise OIDCValidationError("Auth0 OIDC configuration is missing or invalid.")
        resolved_expected_issuer = settings["expected_issuer"]
    elif not _normalize_https_origin(resolved_expected_issuer):
        raise OIDCValidationError("Configured Auth0 expected issuer must be a valid HTTPS URL.")

    claims_source = raw_user if raw_user is not None else _read_streamlit_user_claims()
    claims = extract_and_validate_oidc_claims(
        claims_source,
        expected_issuer=resolved_expected_issuer,
        now_ts=now_ts,
    )

    if session is not None:
        db_user = get_or_provision_oidc_user(
            session,
            auth_provider=claims["auth_provider"],
            external_subject=claims["external_subject"],
            email=claims["email"],
            full_name=claims["full_name"],
            email_verified=claims["email_verified"],
        )
        if not db_user.is_active:
            raise InactiveUserError("User account is inactive.")
        return _to_authenticated_user(db_user)

    with get_db_session() as db_session:
        db_user = get_or_provision_oidc_user(
            db_session,
            auth_provider=claims["auth_provider"],
            external_subject=claims["external_subject"],
            email=claims["email"],
            full_name=claims["full_name"],
            email_verified=claims["email_verified"],
        )
        if not db_user.is_active:
            raise InactiveUserError("User account is inactive.")
        return _to_authenticated_user(db_user)


def require_authenticated_user(
    session: Session | None = None,
    *,
    raw_user: Mapping[str, Any] | None = None,
    expected_issuer: str | None = None,
    now_ts: float | None = None,
) -> AuthenticatedUser:
    """
    Enforce authentication in `APP_STORAGE_MODE=postgres` and synchronize session isolation.
    Resets user-scoped session state immediately if the signed-in identity changes.
    """
    if not is_postgres_mode():
        raise AuthError("require_authenticated_user() is only valid in PostgreSQL storage mode.")

    user = resolve_authenticated_user(
        session=session,
        raw_user=raw_user,
        expected_issuer=expected_issuer,
        now_ts=now_ts,
    )
    identity_key = f"{user.auth_provider}:{user.external_subject}:{user.id}"
    prev_identity = st.session_state.get(_AUTH_IDENTITY_SESSION_KEY)
    if prev_identity is not None and prev_identity != identity_key:
        from ui.state import reset_user_session_state

        logger.info("Authenticated identity changed; resetting session workspace state.")
        reset_user_session_state()

    st.session_state[_AUTH_IDENTITY_SESSION_KEY] = identity_key
    return user


def _validate_current_server_claims(
    *,
    expected_issuer: str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Validate Auth0 config + current `st.user` OIDC claims without touching DB."""
    resolved_expected_issuer = expected_issuer
    if resolved_expected_issuer is None:
        settings = get_configured_auth_settings()
        if not settings.get("configured") or not settings.get("expected_issuer"):
            raise OIDCValidationError("Auth0 OIDC configuration is missing or invalid.")
        resolved_expected_issuer = settings["expected_issuer"]
    elif not _normalize_https_origin(resolved_expected_issuer):
        raise OIDCValidationError("Configured Auth0 expected issuer must be a valid HTTPS URL.")

    return extract_and_validate_oidc_claims(
        _read_streamlit_user_claims(),
        expected_issuer=resolved_expected_issuer,
        now_ts=now_ts,
    )


def require_admin(
    user: AuthenticatedUser | None = None,
    *,
    session: Session | None = None,
    expected_issuer: str | None = None,
    now_ts: float | None = None,
) -> AuthenticatedUser:
    """
    Verify server-side PostgreSQL admin privileges with fresh database lookup.

    Security guarantees:
    - Never trusts `role` or `is_active` from a previously supplied `AuthenticatedUser`.
    - Validates the current OIDC identity (`iss` + `sub` bound to `auth0`).
    - Re-fetches the user row freshly from PostgreSQL by internal UUID (never provisions).
    - Enforces strict identity binding when `user` is supplied.
    """
    if not is_postgres_mode():
        raise AuthError("require_admin() is only valid in PostgreSQL storage mode.")

    claims = _validate_current_server_claims(
        expected_issuer=expected_issuer,
        now_ts=now_ts,
    )

    if user is not None and (
        user.auth_provider != TRUSTED_AUTH_PROVIDER
        or user.external_subject != claims["external_subject"]
    ):
        raise AuthError("Authenticated identity mismatch for privileged operation.")

    def _check_fresh_db_user(db_sess: Session) -> AuthenticatedUser:
        if user is not None:
            db_user = get_user_by_id(db_sess, user.id)
        else:
            id_match = get_user_by_identity(
                db_sess,
                TRUSTED_AUTH_PROVIDER,
                claims["external_subject"],
            )
            db_user = (
                get_user_by_id(db_sess, id_match.id)
                if id_match is not None
                else None
            )

        if db_user is None:
            raise AdminRequiredError("Authenticated user account was not found.")

        if (
            db_user.auth_provider != TRUSTED_AUTH_PROVIDER
            or db_user.external_subject != claims["external_subject"]
        ):
            raise AuthError("Authenticated identity mismatch for privileged operation.")

        if not db_user.is_active:
            raise InactiveUserError("User account is inactive.")
        if db_user.role != "admin":
            raise AdminRequiredError("Administrator privileges are required for this action.")

        return _to_authenticated_user(db_user)

    if session is not None:
        return _check_fresh_db_user(session)

    with get_db_session() as db_session:
        return _check_fresh_db_user(db_session)


def logout_current_user(*, session: Session | None = None) -> None:
    """
    Revoke tracked DB auth sessions strictly for the currently validated Auth0 identity,
    guarantee user-scoped session-state reset, and invoke native `st.logout()`.
    """
    from ui.state import reset_user_session_state

    try:
        if is_postgres_mode():
            claims = _validate_current_server_claims(now_ts=-1.0)
            subject = claims["external_subject"]

            if session is not None:
                db_user = get_user_by_identity(session, TRUSTED_AUTH_PROVIDER, subject)
                if db_user is not None:
                    revoke_user_sessions(session, db_user.id)
            else:
                with get_db_session() as db_session:
                    db_user = get_user_by_identity(db_session, TRUSTED_AUTH_PROVIDER, subject)
                    if db_user is not None:
                        revoke_user_sessions(db_session, db_user.id)
    except Exception as exc:
        logger.warning("Failed to revoke tracked sessions during logout (%s).", type(exc).__name__)
    finally:
        reset_user_session_state()
        st.session_state.pop(_AUTH_IDENTITY_SESSION_KEY, None)

        logout_fn = getattr(st, "logout", None)
        if callable(logout_fn):
            logout_fn()
