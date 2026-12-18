from fastapi import APIRouter

from ....modules.usage.service import summarize_usage

from .routes import (
    ACCESS_TOKEN_MINUTES,
    BOOTSTRAP_ADMIN_EMAIL,
    ConsentRequest,
    Depends,
    HTTPAuthorizationCredentials,
    IntegrityError,
    LLM_PROVIDERS,
    LoginRequest,
    RegisterRequest,
    STT_PROVIDERS,
    Session,
    SystemSetting,
    TokenSession,
    User,
    UserProviderConfigUpdate,
    UserSttConfigUpdate,
    _credential_configured,
    _default_model_for_provider,
    _default_stt_model_for_provider,
    _http_error,
    _record_audit_event,
    _stt_server_credential_configured,
    _user_has_credential,
    _user_llm_providers_view,
    _user_llm_setting_key,
    _user_provider_keys,
    _user_stt_providers_view,
    _user_stt_setting_key,
    _user_view,
    bearer,
    create_access_token,
    current_user,
    decode_access_token,
    encrypt_secret,
    get_db,
    hash_password,
    select,
    success,
    utc_now,
    verify_password,
)

def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    email = str(payload.email).strip().lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise _http_error("EMAIL_ALREADY_REGISTERED", "An account with this email already exists.", 409)
    role = "admin" if BOOTSTRAP_ADMIN_EMAIL and email == BOOTSTRAP_ADMIN_EMAIL else "user"
    user = User(email=email, password_hash=hash_password(payload.password), role=role)
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise _http_error("EMAIL_ALREADY_REGISTERED", "An account with this email already exists.", 409) from error
    token = create_access_token(user.id, db)
    _record_audit_event(db, user.id, "auth.registered", "user", user.id)
    return success({"access_token": token, "token_type": "bearer", "expires_in": ACCESS_TOKEN_MINUTES * 60, "user": _user_view(user)}, code=201)

def login(payload: LoginRequest, db: Session = Depends(get_db)):
    email = str(payload.email).strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise _http_error("AUTHENTICATION_FAILED", "Email or password is incorrect.", 401)
    token = create_access_token(user.id, db)
    _record_audit_event(db, user.id, "auth.login", "user", user.id)
    return success({"access_token": token, "token_type": "bearer", "expires_in": ACCESS_TOKEN_MINUTES * 60, "user": _user_view(user)})

def me(user: User = Depends(current_user)):
    return success(_user_view(user))

def logout(
    _user: User = Depends(current_user),
    token_credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
):
    if token_credentials:
        claims = decode_access_token(token_credentials.credentials)
        token_session = db.get(TokenSession, claims["jti"])
        if token_session:
            token_session.revoked_at = utc_now()
            db.commit()
        _record_audit_event(db, _user.id, "auth.logout", "user", _user.id)
    return success({"message": "Logout successful."})

def update_consent(payload: ConsentRequest, db: Session = Depends(get_db), user: User = Depends(current_user)):
    user.external_processing_consent = payload.external_processing_consent
    db.commit()
    _record_audit_event(
        db,
        user.id,
        "privacy.consent_updated",
        "user",
        user.id,
        {"external_processing_consent": payload.external_processing_consent},
    )
    return success(_user_view(user))

def get_my_usage(days: int = 30, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return success(summarize_usage(db, user_id=user.id, days=min(max(days, 1), 365)))


def get_my_llm_providers(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return success(_user_llm_providers_view(db, user.id))


def update_my_llm_config(
    payload: UserProviderConfigUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    provider = payload.provider
    key_name = _user_llm_setting_key(user.id)
    setting = db.get(SystemSetting, key_name)
    current_val = dict(setting.value) if setting and isinstance(setting.value, dict) else {}
    encrypted_keys = dict(current_val.get("encrypted_keys") or {}) if isinstance(current_val.get("encrypted_keys"), dict) else {}

    if payload.clear_api_key:
        encrypted_keys.pop(provider, None)
    if payload.api_key is not None and payload.api_key.strip():
        encrypted_keys[provider] = encrypt_secret(payload.api_key.strip())

    has_user_key = provider in encrypted_keys and bool(encrypted_keys[provider])
    has_key = has_user_key or _credential_configured(provider)
    if payload.enabled and not has_key:
        raise _http_error(
            "LLM_PROVIDER_AUTH_FAILED",
            f"Enter an API key for {provider} before enabling it.",
            409,
        )

    chosen_model = (payload.model or "").strip() or _default_model_for_provider(provider)
    new_value = {
        "provider": provider,
        "model": chosen_model,
        "enabled": payload.enabled,
        "encrypted_keys": encrypted_keys,
    }
    if setting is None:
        db.add(SystemSetting(key=key_name, value=new_value))
    else:
        setting.value = new_value
    db.commit()
    _record_audit_event(
        db,
        user.id,
        "user.llm_configured",
        "llm_provider",
        provider,
        {"model": chosen_model, "enabled": payload.enabled, "has_user_key": has_user_key},
    )
    return success(_user_llm_providers_view(db, user.id))


def delete_my_llm_key(
    provider: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    if provider not in LLM_PROVIDERS:
        raise _http_error("REQUEST_VALIDATION_FAILED", "Unsupported LLM provider.", 422)
    key_name = _user_llm_setting_key(user.id)
    setting = db.get(SystemSetting, key_name)
    if setting and isinstance(setting.value, dict):
        current_val = dict(setting.value)
        encrypted_keys = dict(current_val.get("encrypted_keys") or {}) if isinstance(current_val.get("encrypted_keys"), dict) else {}
        encrypted_keys.pop(provider, None)
        current_val["encrypted_keys"] = encrypted_keys
        setting.value = current_val
        db.commit()
        _record_audit_event(db, user.id, "user.llm_key_removed", "llm_provider", provider)
    return success(_user_llm_providers_view(db, user.id))


def get_my_stt_providers(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return success(_user_stt_providers_view(db, user.id))


def update_my_stt_config(
    payload: UserSttConfigUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    provider = payload.provider
    key_name = _user_stt_setting_key(user.id)
    setting = db.get(SystemSetting, key_name)
    current_val = dict(setting.value) if setting and isinstance(setting.value, dict) else {}
    encrypted_keys = (
        dict(current_val.get("encrypted_keys") or {})
        if isinstance(current_val.get("encrypted_keys"), dict)
        else {}
    )

    if payload.clear_api_key:
        encrypted_keys.pop(provider, None)
    if payload.api_key is not None and payload.api_key.strip():
        encrypted_keys[provider] = encrypt_secret(payload.api_key.strip())

    has_user_key = provider in encrypted_keys and bool(encrypted_keys[provider])
    if not (has_user_key or _stt_server_credential_configured(provider)):
        raise _http_error(
            "ASR_PROCESSING_FAILED",
            f"Enter an API key for {provider} speech-to-text before selecting it.",
            409,
        )

    chosen_model = (payload.model or "").strip() or _default_stt_model_for_provider(provider)
    new_value = {
        "provider": provider,
        "model": chosen_model,
        "encrypted_keys": encrypted_keys,
    }
    if setting is None:
        db.add(SystemSetting(key=key_name, value=new_value))
    else:
        setting.value = new_value
    db.commit()
    _record_audit_event(
        db,
        user.id,
        "user.stt_configured",
        "stt_provider",
        provider,
        {"model": chosen_model, "has_user_key": has_user_key},
    )
    return success(_user_stt_providers_view(db, user.id))


def delete_my_stt_key(
    provider: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    if provider not in STT_PROVIDERS:
        raise _http_error("REQUEST_VALIDATION_FAILED", "Unsupported STT provider.", 422)
    key_name = _user_stt_setting_key(user.id)
    setting = db.get(SystemSetting, key_name)
    if setting and isinstance(setting.value, dict):
        current_val = dict(setting.value)
        encrypted_keys = (
            dict(current_val.get("encrypted_keys") or {})
            if isinstance(current_val.get("encrypted_keys"), dict)
            else {}
        )
        encrypted_keys.pop(provider, None)
        current_val["encrypted_keys"] = encrypted_keys
        setting.value = current_val
        db.commit()
        _record_audit_event(db, user.id, "user.stt_key_removed", "stt_provider", provider)
    return success(_user_stt_providers_view(db, user.id))


router = APIRouter()
router.add_api_route("/auth/register", register, methods=["POST"], status_code=201)
router.add_api_route("/auth/login", login, methods=["POST"])
router.add_api_route("/auth/me", me, methods=["GET"])
router.add_api_route("/auth/logout", logout, methods=["POST"])
router.add_api_route("/users/me/consent", update_consent, methods=["PATCH"])
router.add_api_route("/users/me/usage", get_my_usage, methods=["GET"])
router.add_api_route("/users/me/llm/providers", get_my_llm_providers, methods=["GET"])
router.add_api_route("/users/me/llm/config", update_my_llm_config, methods=["PATCH"])
router.add_api_route("/users/me/llm/keys/{provider}", delete_my_llm_key, methods=["DELETE"])
router.add_api_route("/users/me/stt/providers", get_my_stt_providers, methods=["GET"])
router.add_api_route("/users/me/stt/config", update_my_stt_config, methods=["PATCH"])
router.add_api_route("/users/me/stt/keys/{provider}", delete_my_stt_key, methods=["DELETE"])
