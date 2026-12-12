"""Single SDK sender with one replaceable target; starts paused, no SDK ownership."""
from collections import deque
import threading
import time

from .hardware import CommandLimiter, validate_command


class LatestCommandSender:
    def __init__(self, sdk, max_age=.25, clock=time.monotonic, *, validator=validate_command):
        self.sdk = sdk
        self.clock = clock
        self.validate = validator
        self.max_age = max_age
        self.condition = threading.Condition()
        self.active = self.stopping = self.busy = False
        self.pending = self.limiter = None
        self.receipts = deque()
        self.error = None
        self.sent = self.replaced = self.expired = 0
        self.last_command = self.last_time = None
        self.thread = threading.Thread(target=self._run, name='uhm-sdk-sender', daemon=True)
        self.thread.start()

    def arm(self, measured, command_rate=None):
        measured = self.validate(measured)
        self.pause()
        with self.condition:
            if self.stopping or self.error is not None:
                raise RuntimeError('SDK sender is closed or failed')
            self.limiter = (CommandLimiter(measured, self.clock(), command_rate, validator=self.validate)
                            if command_rate is not None else None)
            self.active = True

    def submit(self, command, observed_at, source_frame):
        command = self.validate(command)
        with self.condition:
            if self.error is not None:
                raise RuntimeError(f'SDK sender failed: {self.error}')
            if not self.active or self.stopping:
                return False
            if self.pending is not None:
                self.replaced += 1
            self.pending = (command, observed_at, source_frame)
            self.condition.notify_all()
            return True

    def pause(self):
        with self.condition:
            self.active = False
            self.pending = None
            self.condition.notify_all()
            # A selected call may already be in flight. Return only after it
            # finishes, before the main thread reads feedback or sets speed.
            while self.busy:
                self.condition.wait()
            self.limiter = None

    def poll(self):
        with self.condition:
            events = list(self.receipts)
            self.receipts.clear()
            return dict(sent=self.sent, replaced=self.replaced, expired=self.expired,
                        last_command=None if self.last_command is None else self.last_command.copy(),
                        last_time=self.last_time, error=self.error), events

    def close(self):
        with self.condition:
            self.active = False
            self.pending = None
            self.stopping = True
            self.condition.notify_all()
        # Never shut down the shared SDK bus while its send is in flight.
        self.thread.join()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or (self.active and self.pending is not None))
                if self.stopping:
                    return
                command, observed_at, source_frame = self.pending
                self.pending = None
                started = self.clock()
                age = started - observed_at
                if not 0 <= age <= self.max_age:
                    self.expired += 1
                    self.condition.notify_all()
                    continue
                limiter = self.limiter
                self.busy = True
            try:
                if limiter is not None:
                    command = limiter.step(command, started)
                self.sdk.send(command)
                completed = self.clock()
            except Exception as exc:
                with self.condition:
                    self.error = f'{type(exc).__name__}: {exc}'
                    self.active = False
                    self.pending = None
                    self.busy = False
                    self.condition.notify_all()
                return
            with self.condition:
                self.sent += 1
                self.last_command = command.copy()
                self.last_time = completed
                self.receipts.append(dict(event='sdk_send', source_frame=source_frame,
                    source_time_monotonic=observed_at, started_time_monotonic=started,
                    completed_time_monotonic=completed, sdk_command_sent=command.copy(),
                    sent_count=self.sent, sdk_send_ms=(completed-started)*1000,
                    frame_age_before_send_ms=age*1000))
                self.busy = False
                self.condition.notify_all()
