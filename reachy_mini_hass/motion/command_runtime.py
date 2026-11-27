"""Command queue helpers for `MovementManager`."""

from __future__ import annotations

import logging
import math
from queue import Empty
from typing import TYPE_CHECKING, Any

from .emotion_moves import EmotionMove, is_emotion_available
from .state_machine import STATE_ANIMATION_MAP, PendingAction, RobotState

if TYPE_CHECKING:
    from .movement_manager import MovementManager

logger = logging.getLogger(__name__)


def poll_commands(manager: "MovementManager") -> None:
    while True:
        try:
            cmd, payload = manager._command_queue.get_nowait()
        except Empty:
            break

        if cmd == "set_state":
            while True:
                try:
                    next_cmd, next_payload = manager._command_queue.get_nowait()
                except Empty:
                    break
                if next_cmd == "set_state":
                    payload = next_payload
                    continue
                handle_command(manager, next_cmd, next_payload)

        handle_command(manager, cmd, payload)


def handle_command(manager: "MovementManager", cmd: str, payload: Any) -> None:
    if cmd == "set_state":
        old_state = manager.state.robot_state
        manager.state.robot_state = payload
        manager.state.last_activity_time = manager._now()

        if payload == RobotState.IDLE and manager._music_active:
            animation_name = "music"
            manager._animation_player.set_animation(animation_name)
        elif payload == RobotState.IDLE and not manager._idle_behavior_enabled():
            animation_name = "none"
            manager._animation_player.stop()
        else:
            animation_name = STATE_ANIMATION_MAP.get(payload.value, "idle")
            manager._animation_player.set_animation(animation_name)

        if payload == RobotState.IDLE and old_state != RobotState.IDLE:
            manager.state.idle_start_time = manager._now()
            manager._start_antenna_unfreeze()
            manager._idle_antenna_smoothed = None
            manager._last_idle_antenna_update = 0.0
            # When listening/thinking/speaking ends and we're back in IDLE
            # under deep sleep mode, smoothly lower the head back into the
            # configured rest pose so the camera is occluded again (unless
            # music is playing, which keeps the head up).
            if manager._rest_pose_wanted():
                from .idle_runtime import transition_or_apply_idle_rest_pose

                transition_or_apply_idle_rest_pose(manager, duration=2.0)

        if payload != RobotState.IDLE:
            # Preserve the current pose anchor during an active conversation.
            # This keeps wakeup turn-to-sound orientation until the session
            # actually ends and `on_idle()` decides how to settle the robot.
            # When idle behavior is disabled, leaving IDLE also needs to lift
            # the head out of the low-energy rest pose. The lift must be an
            # interpolated action, not an instant target jump: the rest pose
            # sits at the edge of the platform's reachable workspace and the
            # daemon's IK silently rejects large direct transitions from
            # there (same constraint as queue_emotion_move's lift_for_emotion).
            # A pending turn_to (DOA) or lift already interpolates to a
            # raised pose and is kept; a pending idle_rest is still lowering
            # the head and must be replaced.
            if old_state == RobotState.IDLE and not manager._idle_behavior_enabled():
                pending = manager._pending_action
                if pending is None or pending.name == "idle_rest":
                    lift = PendingAction(
                        name="lift_for_voice",
                        target_yaw=manager.state.target_yaw,
                        duration=0.6,
                    )
                    start_action(manager, lift)
            manager._idle_antenna_smoothed = None
            manager._last_idle_antenna_update = 0.0
            # Leaving IDLE means we are no longer at deep sleep — clear the
            # latch so the HA Deep Sleep toggle reflects this.
            manager._at_deep_sleep_pose = False
            # Voice phases (LISTENING/THINKING/SPEAKING) and face tracking
            # need body yaw coupled to head yaw. Release any persistent
            # user-commanded body yaw override so the auto-derivation
            # takes over for the duration of the active session.
            manager._user_body_yaw_override = None

        logger.debug("State changed: %s -> %s, animation: %s", old_state.value, payload.value, animation_name)
        return

    if cmd == "action":
        start_action(manager, payload)
        return

    if cmd == "nod":
        amplitude_deg, duration = payload
        do_nod(manager, amplitude_deg, duration)
        return

    if cmd == "shake":
        amplitude_deg, duration = payload
        do_shake(manager, amplitude_deg, duration)
        return

    if cmd == "set_pose":
        if payload.get("x") is not None:
            manager.state.target_x = payload["x"]
        if payload.get("y") is not None:
            manager.state.target_y = payload["y"]
        if payload.get("z") is not None:
            manager.state.target_z = payload["z"]
        if payload.get("roll") is not None:
            manager.state.target_roll = payload["roll"]
        if payload.get("pitch") is not None:
            manager.state.target_pitch = payload["pitch"]
        if payload.get("yaw") is not None:
            manager.state.target_yaw = payload["yaw"]
        if payload.get("antenna_left") is not None:
            manager.state.target_antenna_left = payload["antenna_left"]
        if payload.get("antenna_right") is not None:
            manager.state.target_antenna_right = payload["antenna_right"]
        logger.debug("External pose update: %s", payload)
        return

    if cmd == "emotion_move":
        start_emotion_move(manager, payload)
        return

    if cmd == "set_idle_behavior":
        manager._apply_idle_behavior_enabled(bool(payload))

    if cmd == "set_music_active":
        apply_music_active(manager, bool(payload))


def apply_music_active(manager: "MovementManager", active: bool) -> None:
    """While idle: raise the head and dance the antennas when music starts,
    stop dancing (and lower the head again in deep sleep mode) when it stops.

    During a conversation (not IDLE) nothing changes now: when the session
    ends, on_idle/set_state consult _music_active / _rest_pose_wanted() and
    settle accordingly. In raised idle mode the head is already up.
    """
    if manager._music_active == active:
        return
    manager._music_active = active
    logger.info("Music playback %s", "started" if active else "stopped")
    if manager.state.robot_state != RobotState.IDLE:
        return
    if active:
        manager._animation_player.set_animation("music")
    elif manager._idle_behavior_enabled():
        manager._animation_player.set_animation("idle")
    else:
        manager._animation_player.stop()
    if manager._idle_behavior_enabled():
        return
    if active:
        manager._enqueue_command(
            "action",
            PendingAction(
                name="music_lift",
                target_pitch=0.0,
                target_yaw=0.0,
                target_roll=0.0,
                target_x=0.0,
                target_y=0.0,
                target_z=0.0,
                target_antenna_left=0.0,
                target_antenna_right=0.0,
                duration=1.5,
            ),
            "music_lift",
            timeout=0,
        )
    else:
        from .idle_runtime import transition_or_apply_idle_rest_pose

        transition_or_apply_idle_rest_pose(manager, duration=2.0)


def start_emotion_move(manager: "MovementManager", emotion_name: str) -> None:
    if not is_emotion_available():
        logger.warning("Cannot play emotion '%s': emotion library not available", emotion_name)
        return

    try:
        emotion_move = EmotionMove(emotion_name)
        with manager._emotion_move_lock:
            manager._emotion_move = emotion_move
            manager._emotion_start_time = manager._now()
        # Emotion playback drives the head away from rest pose; reset the
        # at-rest latch so the HA Deep Sleep toggle flips OFF immediately
        # and stays OFF through the whole emotion + post-emotion rest
        # transition.
        manager._at_deep_sleep_pose = False
        logger.info("Started emotion move: %s (duration=%.2fs)", emotion_name, emotion_move.duration)
        # Kick off the bundled .wav alongside the motion. media.play_sound
        # is non-blocking (GStreamer queues it) so this does not slow the
        # control loop. Wrapped so audio failure can never block motion.
        sound_path = emotion_move.sound_path
        if sound_path is not None:
            try:
                manager.robot.media.play_sound(str(sound_path))
            except Exception:
                logger.exception("Emotion '%s': play_sound failed", emotion_name)
    except Exception as e:
        logger.error("Failed to start emotion '%s': %s", emotion_name, e)


def start_action(manager: "MovementManager", action: PendingAction) -> None:
    manager._pending_action = action
    manager._action_start_time = manager._now()
    # Any action moves the head away from (or toward) rest, so we are no
    # longer parked at the deep sleep pose. The idle_rest action's
    # completion in _update_action will latch this back to True if it
    # was an idle_rest and it finishes successfully.
    manager._at_deep_sleep_pose = False
    manager._action_start_pose = {
        "pitch": manager.state.target_pitch,
        "yaw": manager.state.target_yaw,
        "roll": manager.state.target_roll,
        "x": manager.state.target_x,
        "y": manager.state.target_y,
        "z": manager.state.target_z,
        "antenna_left": manager.state.target_antenna_left,
        "antenna_right": manager.state.target_antenna_right,
    }
    logger.debug("Starting action: %s", action.name)


def do_nod(manager: "MovementManager", amplitude_deg: float, duration: float) -> None:
    amplitude_rad = math.radians(amplitude_deg)
    half_duration = duration / 2
    action_down = PendingAction(name="nod_down", target_pitch=amplitude_rad, duration=half_duration)
    start_action(manager, action_down)


def do_shake(manager: "MovementManager", amplitude_deg: float, duration: float) -> None:
    amplitude_rad = math.radians(amplitude_deg)
    half_duration = duration / 2
    action_left = PendingAction(name="shake_left", target_yaw=-amplitude_rad, duration=half_duration)
    start_action(manager, action_left)
