"""Dynamic PHY Profile Adaptation (Link Adaptation) Controller for VoLoRa.

Allows:
- Selecting any custom subset of PHY profiles allowed for automatic switching
  (e.g., only SF5/SF6/SF7, or including GFSK / SF9 / BW125).
- Pausing / resuming automatic switching at any time (even mid-flight).
- Hysteresis + cooldown to prevent ping-pong oscillations.
- Automatic safety revert if the peer stops responding right after a switch.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from .phy import PHYProfile, PROFILES


_PROFILES_BY_ID: dict[int, PHYProfile] = {p.profile_id: p for p in PROFILES.values()}


def profile_by_id(profile_id: int) -> PHYProfile | None:
    return _PROFILES_BY_ID.get(profile_id)


def sort_profiles_fast_to_robust(profile_names: list[str]) -> list[PHYProfile]:
    """Order valid profiles from highest bitrate (index 0) to highest sensitivity (last)."""
    valid = [PROFILES[name] for name in dict.fromkeys(profile_names) if name in PROFILES]
    # Primary key: effective goodput descending (fastest first)
    # Secondary key: sensitivity descending (least sensitive first)
    valid.sort(
        key=lambda p: (p.effective_goodput_bps(252, 8, 0.25, 0.90), p.sensitivity_dbm),
        reverse=True,
    )
    return valid


@dataclass
class AdaptationConfig:
    down_loss_pct: int = 20
    down_snr_margin_db: float = 2.5
    down_streak_req: int = 2
    up_loss_pct: int = 5
    up_snr_margin_db: float = 6.0
    up_streak_req: int = 4
    cooldown_s: float = 6.0
    revert_after_missed_fb: int = 3


class PhyAdaptationController:
    """Thread-safe link-adaptation state machine with pause & profile-subset control."""

    def __init__(
        self,
        current_profile: PHYProfile,
        allowed_profiles: list[str] | None = None,
        enabled: bool = False,
        cfg: AdaptationConfig | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.cfg = cfg or AdaptationConfig()
        self._enabled = bool(enabled)
        self._paused = False
        self._current = current_profile
        self._previous: PHYProfile | None = None
        self._reconfig_seq = 0

        if allowed_profiles:
            names = list(allowed_profiles)
            if current_profile.name not in names:
                names.append(current_profile.name)
        else:
            names = [current_profile.name]
        self._ladder = sort_profiles_fast_to_robust(names)

        self._bad_streak = 0
        self._good_streak = 0
        self._last_switch_t = 0.0
        self._awaiting_post_switch_fb = False
        self._missed_fb_since_switch = 0

    @property
    def current_profile(self) -> PHYProfile:
        with self._lock:
            return self._current

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._enabled and (not self._paused) and len(self._ladder) > 1

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def allowed_profile_names(self) -> list[str]:
        with self._lock:
            return [p.name for p in self._ladder]

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            self._bad_streak = 0
            self._good_streak = 0

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            if paused:
                self._bad_streak = 0
                self._good_streak = 0

    def set_allowed_profiles(self, profile_names: list[str]) -> list[str]:
        with self._lock:
            names = list(profile_names)
            if self._current.name not in names:
                names.append(self._current.name)
            self._ladder = sort_profiles_fast_to_robust(names)
            self._bad_streak = 0
            self._good_streak = 0
            return [p.name for p in self._ladder]

    def next_reconfig_seq(self) -> int:
        with self._lock:
            self._reconfig_seq = (self._reconfig_seq + 1) & 0xFF
            return self._reconfig_seq

    def commit_switch(self, new_profile: PHYProfile, now_s: float | None = None, is_revert: bool = False) -> None:
        with self._lock:
            t = time.monotonic() if now_s is None else now_s
            self._previous = None if is_revert else self._current
            self._current = new_profile
            if all(p.profile_id != new_profile.profile_id for p in self._ladder):
                self._ladder = sort_profiles_fast_to_robust([p.name for p in self._ladder] + [new_profile.name])
            self._last_switch_t = t
            self._bad_streak = 0
            self._good_streak = 0
            self._awaiting_post_switch_fb = not is_revert
            self._missed_fb_since_switch = 0

    def _current_index_locked(self) -> int:
        for idx, p in enumerate(self._ladder):
            if p.profile_id == self._current.profile_id:
                return idx
        return 0

    def on_feedback(self, snr_db: float, loss_pct: int, now_s: float | None = None) -> PHYProfile | None:
        """Evaluate RX feedback; returns target PHYProfile if a switch is recommended."""
        with self._lock:
            t = time.monotonic() if now_s is None else now_s
            # Confirmed link alive on current profile -> cancel post-switch revert watch
            self._awaiting_post_switch_fb = False
            self._missed_fb_since_switch = 0

            if not self._enabled or self._paused or len(self._ladder) <= 1:
                return None
            if (t - self._last_switch_t) < self.cfg.cooldown_s:
                return None

            idx = self._current_index_locked()
            snr_margin = snr_db - self._current.snr_demod_floor_db

            is_bad = (loss_pct >= self.cfg.down_loss_pct) or (snr_margin < self.cfg.down_snr_margin_db)
            is_good = (loss_pct <= self.cfg.up_loss_pct) and (snr_margin >= self.cfg.up_snr_margin_db)

            if is_bad:
                self._bad_streak += 1
                self._good_streak = 0
                if self._bad_streak >= self.cfg.down_streak_req and idx + 1 < len(self._ladder):
                    return self._ladder[idx + 1]
            elif is_good:
                self._good_streak += 1
                self._bad_streak = 0
                if self._good_streak >= self.cfg.up_streak_req and idx > 0:
                    return self._ladder[idx - 1]
            else:
                self._bad_streak = 0
                self._good_streak = 0

            return None

    def on_feedback_missed(self, now_s: float | None = None) -> PHYProfile | None:
        """Track missed feedbacks; reverts to previous profile if link went dark right after a switch."""
        with self._lock:
            if not self._awaiting_post_switch_fb or self._previous is None:
                return None
            self._missed_fb_since_switch += 1
            if self._missed_fb_since_switch >= self.cfg.revert_after_missed_fb:
                prev = self._previous
                self._awaiting_post_switch_fb = False
                self._missed_fb_since_switch = 0
                return prev
            return None
