"""Televiz render thread that owns the OpenXR session of the Quest teleop (QUEST_CAMERA=quad).

``isaacteleop.viz`` (Televiz, DisplayMode.kXr) creates the OpenXR session; DeviceIO borrows its
handles (``get_oxr_handles``). Same lifecycle as isaacteleop's ``TwinRunner`` and
``scripts/quest_viz_probe.py`` (phase 0 GO, 2026-12-03):

    start()            render thread creates the VizSession, layers via ``make_hooks``
    <DeviceIO opens on ``handles``>
    begin_rendering()  frame loop: hook.tick() for each hook, then session.render()
    stop_rendering()   leave the frame loop (session still alive)
    <DeviceIO closes>
    destroy()          VizSession destroyed on its own thread

Every wait is bounded and the thread is a daemon, so a stuck OpenXR/Vulkan call can delay
shutdown by a few seconds but never block it.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Sequence

# Session states that end the frame loop: the caller then closes DeviceIO and reopens.
_DEAD_STATES = ("kStopping", "kLost", "kDestroyed")


class VizRenderThread:
    def __init__(
        self,
        extensions: Sequence[str],
        app_name: str,
        *,
        make_hooks: Callable[[Any], Sequence[Any]] | None = None,
        system_wait_s: int = 1,
        create_timeout_s: float = 15.0,
        join_timeout_s: float = 3.0,
        stats_period_s: float = 10.0,
        viz_module: Any = None,
        log: Callable[[str], None] | None = None,
    ):
        self._ext, self._app = list(extensions), app_name
        self._make_hooks = make_hooks
        self._system_wait_s = int(system_wait_s)
        self._create_timeout_s = create_timeout_s
        self._join_timeout_s = join_timeout_s
        self._stats_period_s = stats_period_s
        self._viz = viz_module
        self._log = log or (lambda msg: print(msg, flush=True))
        self.handles: tuple | None = None
        self.error: BaseException | None = None
        self.frames = 0
        self._created, self._go = threading.Event(), threading.Event()
        self._stop, self._loop_done, self._destroy = (threading.Event() for _ in range(3))
        self._destroyed = threading.Event()
        self._thread = threading.Thread(target=self._run, name="quest-viz", daemon=True)

    # --- control (caller thread) ---------------------------------------------
    def start(self) -> tuple:
        """Create the session on the render thread; return its OpenXR handles or raise."""
        self._thread.start()
        if not self._created.wait(self._create_timeout_s):
            self._abandon()
            raise RuntimeError(f"Televiz session not created within {self._create_timeout_s:.0f} s")
        if self.error is not None:
            self._abandon()
            raise RuntimeError(f"Televiz session failed: {self.error}") from self.error
        if self.handles is None:
            self._abandon()
            raise RuntimeError("Televiz session has no OpenXR handles (not in XR mode?)")
        return self.handles

    def begin_rendering(self) -> None:
        self._go.set()

    def stop_rendering(self) -> bool:
        """Leave the frame loop; True if it ended within the timeout."""
        self._stop.set()
        self._go.set()
        done = self._loop_done.wait(self._join_timeout_s)
        if not done:
            self._log(f"[Quest] Televiz frame loop still busy after {self._join_timeout_s:.0f} s; "
                      "continuing shutdown")
        return done

    def destroy(self) -> bool:
        """Destroy the session on its thread; True if it finished within the timeout."""
        self._stop.set()
        self._go.set()
        self._destroy.set()
        self._thread.join(self._join_timeout_s)
        if self._thread.is_alive():
            self._log(f"[Quest] Televiz session not destroyed after {self._join_timeout_s:.0f} s; "
                      "leaving it to process exit")
            return False
        return True

    @property
    def alive(self) -> bool:
        return self.error is None and not self._loop_done.is_set()

    def _abandon(self) -> None:
        """Start failed or timed out: let the thread destroy whatever it created, if it ever does."""
        self._stop.set()
        self._go.set()
        self._destroy.set()

    # --- render thread --------------------------------------------------------
    def _state_name(self, session: Any) -> str:
        state = session.get_state()
        return getattr(state, "name", str(state).rsplit(".", 1)[-1])

    def _run(self) -> None:
        session = None
        try:
            viz = self._viz
            if viz is None:
                import isaacteleop.viz as viz

            cfg = viz.VizSessionConfig()
            cfg.mode = viz.DisplayMode.kXr
            cfg.app_name = self._app
            cfg.required_extensions = self._ext
            cfg.xr_system_wait_seconds = self._system_wait_s
            cfg.clear_color = (0.05, 0.05, 0.05, 1.0)
            session = viz.VizSession.create(cfg)
            hooks = list(self._make_hooks(session)) if self._make_hooks else []
            self.handles = session.get_oxr_handles()
            self._created.set()

            self._go.wait()
            try:
                self._frame_loop(session, hooks)
            finally:
                self._loop_done.set()
            self._destroy.wait()
        except BaseException as exc:
            if self.error is None:
                self.error = exc
        finally:
            self._created.set()
            self._loop_done.set()
            if session is not None:
                try:
                    session.destroy()
                except Exception as exc:
                    self._log(f"[Quest] Televiz destroy: {exc}")
            self._destroyed.set()

    def _frame_loop(self, session: Any, hooks: list) -> None:
        last_stats = time.monotonic()
        hook_errors = 0
        while not self._stop.is_set():
            state = self._state_name(session)
            if state in _DEAD_STATES or session.should_close():
                raise RuntimeError(f"Televiz session ended (state {state})")
            for hook in hooks:
                try:
                    hook.tick()
                except Exception as exc:  # a broken camera must not stop tracking
                    hook_errors += 1
                    if hook_errors == 1 or hook_errors % 500 == 0:
                        self._log(f"[Quest] camera layer error #{hook_errors}: {exc!r}")
            session.render()
            self.frames += 1
            if time.monotonic() - last_stats > self._stats_period_s:
                last_stats = time.monotonic()
                st = session.get_frame_timing_stats()
                self._log(f"[Quest] Televiz {st.render_fps:.0f}/{st.target_fps:.0f} fps, "
                          f"missed {st.missed_frames}, stale layers {st.stale_layers}, "
                          f"state {state}")
