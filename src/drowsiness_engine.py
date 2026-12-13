from collections import deque
import time


class DrowsinessEngine:
    """
    Experimental real-time drowsiness detection engine.

    Inputs:
        eye_closed: True if eyes are closed, False if open, None if unavailable.
        yawning: True if yawning, False if not yawning, None if unavailable.

    PERCLOS is estimated from sampled eye predictions.
    """

    def __init__(
        self,
        perclos_window=60.0,
        sample_interval=0.2,
        warning_eye_seconds=1.5,
        drowsy_eye_seconds=3.0,
        warning_yawn_seconds=1.0,
        warning_perclos=0.20,
        drowsy_perclos=0.40,
    ):
        self.perclos_window = perclos_window
        self.sample_interval = sample_interval

        self.warning_eye_seconds = warning_eye_seconds
        self.drowsy_eye_seconds = drowsy_eye_seconds
        self.warning_yawn_seconds = warning_yawn_seconds

        self.warning_perclos = warning_perclos
        self.drowsy_perclos = drowsy_perclos

        # Eye monitoring history: (timestamp, eyes_closed)
        self.eye_history = deque()

        # Active event timers
        self.eye_closed_start = None
        self.yawn_start = None

        # Yawn event tracking
        self.yawn_events = deque()
        self.yawn_event_active = False

        # Monitoring information
        self.monitoring_start = None
        self.last_sample_time = None

    def reset(self):
        """Reset all monitoring information."""

        self.eye_history.clear()
        self.yawn_events.clear()

        self.eye_closed_start = None
        self.yawn_start = None
        self.yawn_event_active = False

        self.monitoring_start = None
        self.last_sample_time = None

    def update(self, eye_closed, yawning, timestamp=None):
        """
        Update the engine with the latest predictions.

        Returns a dictionary containing:
            status
            perclos
            eye_closed_duration
            yawn_duration
            yawn_count
            message
        """

        if timestamp is None:
            timestamp = time.monotonic()

        # If no eye or face information is available,
        # do not assume the driver is alert.
        if eye_closed is None:
            self.eye_closed_start = None
            self.yawn_start = None
            self.yawn_event_active = False

            return self._result(
                timestamp,
                "NO FACE",
                "Face or eyes not detected"
            )

        if self.monitoring_start is None:
            self.monitoring_start = timestamp

        # ------------------------------------------
        # EYE CLOSURE TRACKING
        # ------------------------------------------

        if eye_closed:
            if self.eye_closed_start is None:
                self.eye_closed_start = timestamp
        else:
            self.eye_closed_start = None

        eye_closed_duration = (
            timestamp - self.eye_closed_start
            if self.eye_closed_start is not None
            else 0.0
        )

        # ------------------------------------------
        # PERCLOS SAMPLING
        # ------------------------------------------

        if (
            self.last_sample_time is None
            or timestamp - self.last_sample_time >= self.sample_interval
        ):
            self.eye_history.append((timestamp, bool(eye_closed)))
            self.last_sample_time = timestamp

        # Remove samples outside the rolling window.
        cutoff = timestamp - self.perclos_window

        while (
            self.eye_history
            and self.eye_history[0][0] < cutoff
        ):
            self.eye_history.popleft()

        perclos = self._calculate_perclos()

        monitoring_duration = (
            timestamp - self.monitoring_start
        )

        # Require at least 10 seconds of monitoring
        # before using PERCLOS for alert decisions.
        perclos_ready = monitoring_duration >= 10.0

        # ------------------------------------------
        # YAWN TRACKING
        # ------------------------------------------

        yawn_duration = 0.0

        if yawning is True:

            if self.yawn_start is None:
                self.yawn_start = timestamp

            yawn_duration = timestamp - self.yawn_start

            # Count one event per continuous yawn.
            if (
                yawn_duration >= self.warning_yawn_seconds
                and not self.yawn_event_active
            ):
                self.yawn_events.append(timestamp)
                self.yawn_event_active = True

        elif yawning is False:
            self.yawn_start = None
            self.yawn_event_active = False

        # If yawn detection is unavailable, do not
        # count it as either a yawn or a confirmed end.
        elif yawning is None:
            self.yawn_start = None
            self.yawn_event_active = False

        # Keep only yawns from the last 60 seconds.
        while (
            self.yawn_events
            and timestamp - self.yawn_events[0] > 60.0
        ):
            self.yawn_events.popleft()

        yawn_count = len(self.yawn_events)

        # ------------------------------------------
        # ALERT LEVEL
        # ------------------------------------------

        status = "NORMAL"
        message = "Driver appears alert"

        # DROWSY conditions
        if (
            eye_closed_duration >= self.drowsy_eye_seconds
            or (
                perclos_ready
                and perclos >= self.drowsy_perclos
            )
            or yawn_count >= 3
        ):
            status = "DROWSY"
            message = "High drowsiness indicators detected"

        # WARNING conditions
        elif (
            eye_closed_duration >= self.warning_eye_seconds
            or yawn_duration >= self.warning_yawn_seconds
            or (
                perclos_ready
                and perclos >= self.warning_perclos
            )
            or yawn_count >= 2
        ):
            status = "WARNING"
            message = "Possible signs of drowsiness"

        return {
            "status": status,
            "perclos": perclos,
            "eye_closed_duration": eye_closed_duration,
            "yawn_duration": yawn_duration,
            "yawn_count": yawn_count,
            "message": message,
        }

    def _calculate_perclos(self):
        """Calculate the percentage of closed-eye samples."""

        if not self.eye_history:
            return 0.0

        closed_samples = sum(
            1 for _, closed in self.eye_history if closed
        )

        total_samples = len(self.eye_history)

        return closed_samples / total_samples

    def _result(self, timestamp, status, message):
        return {
            "status": status,
            "perclos": self._calculate_perclos(),
            "eye_closed_duration": 0.0,
            "yawn_duration": 0.0,
            "yawn_count": len(self.yawn_events),
            "message": message,
        }