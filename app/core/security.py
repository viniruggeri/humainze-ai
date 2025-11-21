"""Security utilities: OAuth2, RBAC, JWT tokens with RSA validation."""
from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from app.core.config import get_settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer()


class TokenData(BaseModel):
    """Token payload data."""

    sub: Optional[str] = None
    roles: List[str] = []
    team_tag: Optional[str] = None
    team_id: Optional[int] = None


class User(BaseModel):
    """User model."""

    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: bool = False
    is_admin: bool = False
    roles: List[str] = []
    team_tag: Optional[str] = None
    team_id: Optional[int] = None


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against a hashed password."""
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """Hash a password."""
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create JWT access token."""
    settings = get_settings()
    to_encode = data.copy()

    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=settings.access_token_expire_minutes)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)
    return encoded_jwt


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)
) -> User:
    """Extract and validate current user from JWT token (RSA validation)."""
    settings = get_settings()
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    token = credentials.credentials

    try:
        # Try RSA validation first (from Java)
        if settings.jwt_public_key:
            try:
                payload = jwt.decode(
                    token,
                    settings.jwt_public_key,
                    algorithms=[settings.jwt_algorithm],
                    audience=["humanize-clients"],
                    issuer="humainze-dash"
                )
            except JWTError:
                # Fallback to HS256 for internal tokens
                payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
        else:
            # Use HS256 for internal tokens
            payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])

        username: Optional[str] = payload.get("sub")
        if username is None:
            raise credentials_exception

        # Extract roles (can be list or comma-separated string)
        roles_raw = payload.get("roles", [])
        if isinstance(roles_raw, str):
            roles = [r.strip() for r in roles_raw.split(",")]
        else:
            roles = roles_raw

        # Normalize roles (remove ROLE_ prefix if present)
        normalized_roles = []
        for role in roles:
            if role.startswith("ROLE_"):
                normalized_roles.append(role[5:])  # Remove "ROLE_" prefix
            else:
                normalized_roles.append(role)

        token_data = TokenData(
            sub=username,
            roles=normalized_roles,
            team_tag=payload.get("teamTag"),
            team_id=payload.get("teamId")
        )

    except JWTError as e:
        raise credentials_exception

    # Build user object
    user = User(
        username=token_data.sub or "",
        roles=token_data.roles,
        team_tag=token_data.team_tag,
        team_id=token_data.team_id,
        is_admin="ADMIN" in token_data.roles,
    )

    if user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")

    return user


async def require_role(required_roles: List[str]):
    """Dependency to require specific roles."""
    async def role_checker(current_user: User = Depends(get_current_user)) -> User:
        user_roles_upper = [r.upper() for r in current_user.roles]
        required_roles_upper = [r.upper() for r in required_roles]
        
        if not any(role in user_roles_upper for role in required_roles_upper):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required roles: {required_roles}. User has: {current_user.roles}",
            )
        return current_user
    return role_checker


async def get_current_admin_user(current_user: User = Depends(get_current_user)) -> User:
    """Ensure current user has admin privileges."""
    if not current_user.is_admin and "ADMIN" not in [r.upper() for r in current_user.roles]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return current_user


async def get_ia_user(current_user: User = Depends(get_current_user)) -> User:
    """Ensure current user is IA service or admin."""
    user_roles_upper = [r.upper() for r in current_user.roles]
    if "IA" not in user_roles_upper and "ADMIN" not in user_roles_upper:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="IA or Admin role required",
        )
    return current_user
