"""Bridge to google-colab-cli authentication, session management, and runtime APIs.

Calls colab_cli's underlying Python modules directly (never writing to stdout,
which is reserved for MCP JSON-RPC in stdio mode).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import (
    Accelerator,
    Assignment,
    Client,
    ColabRequestError,
    HIGH_MEM_ONLY_ACCELERATORS,
    ListedAssignment,
    PostAssignmentResponse,
    Prod,
    RuntimeProxyInfo,
    Shape,
    TooManyAssignmentsError,
    Variant,
    resolve_assign_shape,
    shape_display_label,
)
from colab_cli.history import HistoryLogger
from colab_cli.state import SessionState, SettingsStore, StateStore
from colab_cli.utils import get_status_code

logger = logging.getLogger(__name__)

TOKEN_REFRESH_MARGIN = timedelta(minutes=5)

GPU_MAP: dict[str, Accelerator] = {
    "t4": Accelerator.T4,
    "l4": Accelerator.L4,
    "g4": Accelerator.G4,
    "a100": Accelerator.A100,
    "h100": Accelerator.H100,
}

TPU_MAP: dict[str, Accelerator] = {
    "v5e1": Accelerator.V5E1,
    "v6e1": Accelerator.V6E1,
}


class ColabMCPError(RuntimeError):
    """Actionable error raised by Colab session operations."""


class SessionResolutionError(ColabMCPError):
    """Raised when a target Colab session cannot be unambiguously resolved."""


@dataclass
class ColabSessionInfo:
    name: Optional[str]
    endpoint: str
    hardware: str
    shape: str
    variant: str
    managed: bool
    url: str
    token_expires_at: Optional[str] = None

    def display_id(self) -> str:
        return self.name or self.endpoint

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "endpoint": self.endpoint,
            "hardware": self.hardware,
            "shape": self.shape,
            "variant": self.variant,
            "managed": self.managed,
            "token_expires_at": self.token_expires_at,
        }


def _hardware_label(accelerator: str) -> str:
    return "CPU" if accelerator == "NONE" else accelerator


def _apply_proxy_info(session: SessionState, info: RuntimeProxyInfo) -> None:
    session.token = info.token
    session.url = info.url
    session.token_expires_at = info.expires_at()


def _assignment_to_session_state(
    assignment: ListedAssignment, name: str
) -> SessionState:
    return SessionState(
        name=name,
        token=assignment.runtime_proxy_info.token,
        url=assignment.runtime_proxy_info.url,
        endpoint=assignment.endpoint,
        token_expires_at=assignment.runtime_proxy_info.expires_at(),
        variant=assignment.variant.name,
        accelerator=assignment.accelerator.value,
        machine_shape=assignment.machine_shape.name,
    )


class ColabSessionBridge:
    """Async-friendly facade around google-colab-cli's Client and StateStore."""

    def __init__(
        self,
        *,
        auth_mode: Optional[str] = None,
        config_path: Optional[str] = None,
        oauth_config_path: Optional[str] = None,
        use_public_api: Optional[bool] = None,
    ) -> None:
        raw_auth = (auth_mode or os.getenv("COLAB_MCP_AUTH") or "oauth2").lower()
        try:
            self.auth_provider = AuthProvider(raw_auth)
        except ValueError as exc:
            raise ColabMCPError(
                f"Invalid auth provider {raw_auth!r}. Expected 'oauth2' or 'adc'."
            ) from exc

        self.config_path = config_path or os.getenv("COLAB_MCP_CONFIG") or None
        self.oauth_config_path = os.path.expanduser(
            oauth_config_path
            or os.getenv("COLAB_MCP_OAUTH_CONFIG")
            or "~/.colab-cli-oauth-config.json"
        )
        if use_public_api is None:
            env_pub = os.getenv("COLAB_MCP_PUBLIC_API")
            if env_pub is not None:
                use_public_api = env_pub.lower() in ("1", "true", "yes")
        self.use_public_api = use_public_api

        state_path = os.path.expanduser(
            self.config_path or "~/.config/colab-cli/sessions.json"
        )
        state_dir = os.path.dirname(state_path)
        if state_dir:
            os.makedirs(state_dir, exist_ok=True)
        os.makedirs(os.path.expanduser("~/.config/colab-cli"), exist_ok=True)
        self._store = StateStore(self.config_path)
        self._settings_store = SettingsStore()
        self._history = HistoryLogger()
        self._client: Optional[Client] = None
        self._lock = asyncio.Lock()

    def _get_client_sync(self) -> Client:
        if self._client is None:
            # Capture any accidental prints from google-colab-cli auth helpers so
            # stdio MCP transport stays clean.
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink):
                try:
                    creds = get_credentials(
                        self.oauth_config_path, provider=self.auth_provider
                    )
                except SystemExit as exc:
                    msg = sink.getvalue().strip()
                    raise ColabMCPError(
                        f"Colab authentication failed (auth={self.auth_provider.value}). "
                        f"{msg or 'Run `colab sessions` or `gcloud auth application-default login` first.'}"
                    ) from exc
            use_pub = (
                self.use_public_api
                if self.use_public_api is not None
                else self._settings_store.load().use_public_api
            )
            self._client = Client(
                Prod(),
                creds,
                use_public_api=use_pub,
                settings_store=self._settings_store,
            )
        return self._client

    def _list_assignments_sync(self) -> list[ListedAssignment]:
        client = self._get_client_sync()
        try:
            return client.list_assignments()
        except ColabRequestError as exc:
            status = get_status_code(exc)
            raise ColabMCPError(
                f"Colab API error (HTTP {status}): {exc}. "
                "Check authentication with `colab whoami`."
            ) from exc

    def _sync_sessions_sync(
        self,
    ) -> tuple[dict[str, SessionState], list[ListedAssignment], list[str]]:
        local_sessions = self._store.list()
        assignments = self._list_assignments_sync()
        by_endpoint = {a.endpoint: a for a in assignments}

        pruned: list[str] = []
        active_local: dict[str, SessionState] = {}
        for name, sess in local_sessions.items():
            if sess.endpoint not in by_endpoint:
                self._store.remove(name)
                self._history.log_event(
                    name, "session_terminated", {"reason": "pruned"}
                )
                pruned.append(name)
            else:
                _apply_proxy_info(sess, by_endpoint[sess.endpoint].runtime_proxy_info)
                self._store.add(sess)
                active_local[name] = sess

        return active_local, assignments, pruned

    async def list_sessions(self) -> tuple[list[ColabSessionInfo], list[str]]:
        """Sync with Colab backend and return (active_sessions, pruned_names)."""
        async with self._lock:
            local, assignments, pruned = await asyncio.to_thread(
                self._sync_sessions_sync
            )

        name_by_endpoint = {s.endpoint: s.name for s in local.values()}
        results: list[ColabSessionInfo] = []
        for a in assignments:
            name = name_by_endpoint.get(a.endpoint)
            expires = (
                local[name].token_expires_at.isoformat()
                if name and local[name].token_expires_at
                else a.runtime_proxy_info.expires_at().isoformat()
            )
            results.append(
                ColabSessionInfo(
                    name=name,
                    endpoint=a.endpoint,
                    hardware=_hardware_label(a.accelerator.value),
                    shape=shape_display_label(a.machine_shape.name),
                    variant=a.variant.name,
                    managed=name is not None,
                    url=a.runtime_proxy_info.url,
                    token_expires_at=expires,
                )
            )
        return results, pruned

    def _create_session_sync(
        self,
        *,
        name: Optional[str],
        gpu: Optional[str],
        tpu: Optional[str],
        high_mem: bool,
    ) -> tuple[SessionState, Optional[str]]:
        if gpu and tpu:
            raise ColabMCPError("Specify either `gpu` or `tpu`, not both.")

        warning: Optional[str] = None
        if tpu:
            key = tpu.strip().lower()
            if key not in TPU_MAP:
                supported = ", ".join(k.upper() for k in TPU_MAP)
                raise ColabMCPError(
                    f"Unsupported TPU {tpu!r}. Supported: {supported}."
                )
            variant = Variant.TPU
            accelerator = TPU_MAP[key]
        elif gpu:
            key = gpu.strip().lower()
            if key not in GPU_MAP:
                supported = ", ".join(k.upper() for k in GPU_MAP)
                raise ColabMCPError(
                    f"Unsupported GPU {gpu!r}. Supported: {supported}."
                )
            variant = Variant.GPU
            accelerator = GPU_MAP[key]
        else:
            variant = Variant.DEFAULT
            accelerator = Accelerator.NONE

        shape = resolve_assign_shape(accelerator, high_mem=high_mem)
        if high_mem and accelerator in HIGH_MEM_ONLY_ACCELERATORS:
            warning = f"--high-mem ignored: {accelerator.value} only offers one machine shape."

        session_name = (name or "").strip() or f"colab-{uuid.uuid4().hex[:6]}"
        existing = self._store.get(session_name)
        if existing is not None:
            # Verify whether the existing session is still live on server.
            assignments = {a.endpoint: a for a in self._list_assignments_sync()}
            if existing.endpoint in assignments:
                _apply_proxy_info(
                    existing, assignments[existing.endpoint].runtime_proxy_info
                )
                self._store.add(existing)
                return existing, f"Reused existing active session '{session_name}'."
            self._store.remove(session_name)

        client = self._get_client_sync()
        try:
            res = client.assign(
                uuid.uuid4(),
                variant=variant,
                accelerator=accelerator,
                shape=shape,
            )
        except TooManyAssignmentsError as exc:
            raise ColabMCPError(
                "Allocation refused: too many active Colab sessions or temporary "
                "capacity/usage limit. Stop an unused session with `colab_stop` "
                "or try another accelerator."
            ) from exc
        except ColabRequestError as exc:
            status = get_status_code(exc)
            if status == 400 and accelerator != Accelerator.NONE:
                raise ColabMCPError(
                    f"Backend rejected accelerator '{accelerator.value}' (HTTP 400). "
                    "Your account may lack quota/entitlement for it. Try GPU 'T4' or CPU."
                ) from exc
            if status in (502, 503, 504):
                raise ColabMCPError(
                    f"Backend returned HTTP {status} allocating {_hardware_label(accelerator.value)}. "
                    "Capacity may be temporarily unavailable, or a first-time account may need "
                    "to accept Colab ToS at https://colab.research.google.com/."
                ) from exc
            raise ColabMCPError(f"Failed to allocate Colab runtime: {exc}") from exc

        if isinstance(res, (PostAssignmentResponse, Assignment)):
            proxy_info = res.runtime_proxy_info
            endpoint = res.endpoint
        else:
            raise ColabMCPError(f"Unexpected assignment response type: {type(res)}")

        sess = SessionState(
            name=session_name,
            token=proxy_info.token,
            url=proxy_info.url,
            endpoint=endpoint,
            token_expires_at=proxy_info.expires_at(),
            variant=variant.value,
            accelerator=accelerator.value,
            machine_shape=shape.name,
        )
        self._store.add(sess)
        self._history.log_event(
            session_name,
            "session_created",
            {
                "endpoint": endpoint,
                "variant": variant.value,
                "accelerator": accelerator.value,
                "machine_shape": sess.machine_shape,
            },
        )
        return sess, warning

    async def create_session(
        self,
        *,
        name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: bool = False,
    ) -> tuple[ColabSessionInfo, Optional[str]]:
        async with self._lock:
            sess, note = await asyncio.to_thread(
                self._create_session_sync,
                name=name,
                gpu=gpu,
                tpu=tpu,
                high_mem=high_mem,
            )
        return (
            ColabSessionInfo(
                name=sess.name,
                endpoint=sess.endpoint,
                hardware=_hardware_label(sess.accelerator),
                shape=shape_display_label(sess.machine_shape),
                variant=sess.variant,
                managed=True,
                url=sess.url,
                token_expires_at=(
                    sess.token_expires_at.isoformat() if sess.token_expires_at else None
                ),
            ),
            note,
        )

    def _adopt_session_sync(self, endpoint: str, name: str) -> SessionState:
        assignments = {a.endpoint: a for a in self._list_assignments_sync()}
        if endpoint not in assignments:
            raise ColabMCPError(
                f"No active server runtime found with endpoint '{endpoint}'."
            )
        sess = _assignment_to_session_state(assignments[endpoint], name=name)
        self._store.add(sess)
        return sess

    async def adopt_session(self, endpoint: str, name: str) -> ColabSessionInfo:
        async with self._lock:
            sess = await asyncio.to_thread(self._adopt_session_sync, endpoint, name)
        return ColabSessionInfo(
            name=sess.name,
            endpoint=sess.endpoint,
            hardware=_hardware_label(sess.accelerator),
            shape=shape_display_label(sess.machine_shape),
            variant=sess.variant,
            managed=True,
            url=sess.url,
            token_expires_at=(
                sess.token_expires_at.isoformat() if sess.token_expires_at else None
            ),
        )

    def _stop_session_sync(self, target: str) -> tuple[str, str]:
        local = self._store.get(target)
        endpoint = local.endpoint if local else target
        name = local.name if local else target

        client = self._get_client_sync()
        try:
            client.unassign(endpoint)
        except ColabRequestError as exc:
            status = get_status_code(exc)
            if status != 404:
                raise ColabMCPError(
                    f"Failed to stop Colab runtime '{target}' ({endpoint}): {exc}"
                ) from exc

        if local:
            self._store.remove(local.name)
            self._history.log_event(
                local.name, "session_terminated", {"reason": "user_stop"}
            )
        else:
            # Also remove any local entry referencing that endpoint.
            for lname, lsess in list(self._store.list().items()):
                if lsess.endpoint == endpoint:
                    self._store.remove(lname)
                    name = lname
        return name, endpoint

    async def stop_session(self, target: str) -> tuple[str, str]:
        async with self._lock:
            return await asyncio.to_thread(self._stop_session_sync, target)

    def _resolve_session_sync(
        self,
        session: Optional[str],
        preferred: Optional[str],
        *,
        force_refresh: bool = False,
    ) -> SessionState:
        def _refresh_if_needed(s: SessionState) -> Optional[SessionState]:
            needs_refresh = (
                force_refresh
                or not s.token_expires_at
                or s.token_expires_at - datetime.now(timezone.utc)
                <= TOKEN_REFRESH_MARGIN
            )
            if not needs_refresh:
                return s
            by_ep = {a.endpoint: a for a in self._list_assignments_sync()}
            if s.endpoint in by_ep:
                _apply_proxy_info(s, by_ep[s.endpoint].runtime_proxy_info)
                self._store.add(s)
                return s
            self._store.remove(s.name)
            return None

        if session:
            local = self._store.get(session)
            if local is not None:
                refreshed = _refresh_if_needed(local)
                if refreshed is not None:
                    return refreshed
                raise SessionResolutionError(
                    f"Session '{session}' is no longer active on Colab (it expired or was stopped). "
                    "Start a new one with `colab_start` or inspect active ones with `colab_sessions`."
                )
            # Check if `session` is a server endpoint ID (orphan runtime).
            by_ep = {a.endpoint: a for a in self._list_assignments_sync()}
            if session in by_ep:
                return _assignment_to_session_state(by_ep[session], name=session)
            available = list(self._store.list().keys())
            ep_list = list(by_ep.keys())
            raise SessionResolutionError(
                f"Session '{session}' not found. Named sessions: {available or 'none'}; "
                f"server endpoints: {ep_list or 'none'}."
            )

        # No explicit session passed: try preferred, then unique local, then unique server.
        if preferred:
            local = self._store.get(preferred)
            if local is not None:
                refreshed = _refresh_if_needed(local)
                if refreshed is not None:
                    return refreshed
            else:
                by_ep = {a.endpoint: a for a in self._list_assignments_sync()}
                if preferred in by_ep:
                    return _assignment_to_session_state(
                        by_ep[preferred], name=preferred
                    )

        active_local, assignments, _ = self._sync_sessions_sync()
        if len(active_local) == 1:
            return next(iter(active_local.values()))
        if len(active_local) > 1:
            names = ", ".join(sorted(active_local.keys()))
            raise SessionResolutionError(
                f"Multiple active sessions found ({names}). Pass `session` explicitly."
            )
        if len(assignments) == 1:
            a = assignments[0]
            return _assignment_to_session_state(a, name=a.endpoint)
        if len(assignments) > 1:
            eps = ", ".join(a.endpoint for a in assignments)
            raise SessionResolutionError(
                f"Multiple unmanaged Colab runtimes found ({eps}). Pass `session` with an endpoint "
                "or adopt one with `colab_sessions`."
            )
        raise SessionResolutionError(
            "No active Colab sessions found. Start one first with `colab_start`."
        )

    async def resolve_session(
        self,
        session: Optional[str] = None,
        *,
        preferred: Optional[str] = None,
        force_refresh: bool = False,
    ) -> SessionState:
        async with self._lock:
            return await asyncio.to_thread(
                self._resolve_session_sync,
                session,
                preferred,
                force_refresh=force_refresh,
            )

    async def save_session_state(self, session_state: SessionState) -> None:
        async with self._lock:
            if self._store.get(session_state.name) is not None:
                await asyncio.to_thread(self._store.add, session_state)

    def _get_usage_sync(self) -> Optional[dict]:
        try:
            client = self._get_client_sync()
            info = client.get_consumption_user_info()
            return {
                "compute_units_balance": round(info.paid_compute_units_balance, 2),
                "burn_rate_per_hour": round(info.consumption_rate_hourly, 2),
                "assignments_count": int(info.assignments_count),
            }
        except Exception as exc:
            logger.debug("Failed to fetch CCU usage: %s", exc)
            return None

    async def get_usage(self) -> Optional[dict]:
        async with self._lock:
            return await asyncio.to_thread(self._get_usage_sync)
