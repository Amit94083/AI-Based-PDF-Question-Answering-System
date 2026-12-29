"""
Authentication, OIDC identity resolution, and authorization guards.
"""

from auth.service import (
    AdminRequiredError,
    AuthError,
    AuthenticatedUser,
    OIDCValidationError,
    UnauthenticatedError,
    extract_and_validate_oidc_claims,
    get_configured_auth_settings,
    logout_current_user,
    require_admin,
    require_authenticated_user,
    resolve_authenticated_user,
)

__all__ = [
    "AdminRequiredError",
    "AuthError",
    "AuthenticatedUser",
    "OIDCValidationError",
    "UnauthenticatedError",
    "extract_and_validate_oidc_claims",
    "get_configured_auth_settings",
    "logout_current_user",
    "require_admin",
    "require_authenticated_user",
    "resolve_authenticated_user",
]
