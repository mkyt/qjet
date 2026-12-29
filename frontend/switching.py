"""Switching models by a request (server.model_switch): one engine fits the GPU, so a request that names another
profile's model gets it only while the model that is loaded is not in use (docs/configuration.md, "Switching models by
request"). Which profile a name means (Names), and when a switch may happen (Gate). The switch itself: server.py
(Server.switch_to)."""

import math
import threading
import time


class Names:
    """What the model name of a request means. served: {profile: the name its model has in the API
    (model.served_model_name)}; home: the profile of the settings file; shipped: the shipped profiles' names."""

    def __init__(self, served, home=None, shipped=()):
        self.served, self.home, self.shipped = served, home, shipped

    def profile_of(self, model, current, current_name=None):
        """The profile a request's `model` means while `current` is in use; None: no profile's name, so the model in
        use answers (clients that send a name of their own go on working). An API name several profiles share means the
        one in use, else the settings file's, else the profile of that name, else the shipped one with the shortest
        name: a client set up for the file's profile never loads another profile of the same model."""
        if not isinstance(model, str) or not model:
            return None
        if model == current or model == (current_name or self.served.get(current)):
            return current
        if self.home and self.served.get(self.home) == model:
            return self.home
        if model in self.served:
            return model
        same = [p for p, name in self.served.items() if name == model]
        return min(same, key=lambda p: (p not in self.shipped, len(p), p)) if same else None

    def others(self, current, current_name=None):
        """The profiles a request can name while `current` is in use (for /v1/models)."""
        return [p for p in sorted(self.served) if p != current and self.profile_of(p, current, current_name) == p]


class Busy(Exception):
    """The model that is loaded is in use (or another one is being loaded). retry_after: seconds."""

    def __init__(self, msg, retry_after):
        super().__init__(msg)
        self.retry_after = max(1, math.ceil(retry_after))


class Gate:
    """Counts the requests that use the model, from when the server accepts them to the end of their response, and
    lets one of them switch it: with no request running and `hold` seconds after the last response (an agent's next
    request comes after its tool ran: without that wait two clients would take turns loading their models). During a
    switch the requests for the new model wait for it, and those for another get Busy."""

    FAIL_S = 60  # after a load that failed, requests for that model get its error this long (each try unloads the other)

    GRACE_S = 0.25  # without a hold: a client has its response a moment before the server counts the request out

    def __init__(self, clock=time.monotonic):
        self.cond, self.clock = threading.Condition(), clock
        self.active = 0      # requests that use the model
        self.last = None     # when the last of them ended
        self.target = None   # the profile a switch is loading
        self.n = 0           # switches started
        self.failed = None   # (switch number, profile, exception, until) of the last one, when it failed

    def enter(self, want, current, switch, hold=0.0, force=False):
        """Counts a request in, after switching to its model when that is needed; leave() ends it. want(current): the
        profile it wants (None: any); current(): the profile in use; switch(profile): loads it, or raises an
        exception with the model in use as before (cooldown = True on it: FAIL_S applies). force: also while the model
        is in use. Raises Busy, or the exception of the switch it started or waited for."""
        waited, grace = None, hold < self.GRACE_S and not force
        with self.cond:
            while True:
                if self.target is not None:
                    if want(self.target) not in (None, self.target):
                        raise Busy(f"the server is loading {self.target}", max(hold, 10))
                    waited = self.n
                    self.cond.wait()
                    continue
                now = current()
                to = want(now)
                if to is None or to == now:
                    self.active += 1
                    return
                if self.failed and self.failed[1] == to and not force:
                    n, _, error, until = self.failed
                    if n == waited or self.clock() < until:
                        raise error
                if self.active and grace:
                    grace = False
                    self.cond.wait_for(lambda: not self.active, self.GRACE_S)
                    continue
                if not force:
                    self.check_unused(now, to, hold)
                self.target = to
                self.n += 1
                break
        try:
            switch(to)
        except BaseException as e:
            with self.cond:
                self.failed = (self.n, to, e, self.clock() + self.FAIL_S * bool(getattr(e, "cooldown", False)))
                self.target = None
                self.cond.notify_all()
            raise
        with self.cond:
            self.failed = self.target = None
            self.active += 1
            self.cond.notify_all()

    def check_unused(self, now, to, hold):
        name = now or "the model"
        if self.active:
            raise Busy(f"{name} is in use ({self.active} request{'s' * (self.active > 1)} running): {to} can be loaded "
                       f"{hold:g} s after its last response", hold)
        left = 0 if self.last is None else hold - (self.clock() - self.last)
        if left > 0:
            raise Busy(f"{name} is in use (its last response ended {hold - left:.0f} s ago): {to} can be loaded in "
                       f"{math.ceil(left)} s", left)

    def leave(self):
        with self.cond:
            self.active -= 1
            self.last = self.clock()
            self.cond.notify_all()

    def touch(self):
        """Counts as a use of the model (a profile chosen in the settings: requests do not take it away at once)."""
        with self.cond:
            self.last = self.clock()

    def switching(self):
        return self.target is not None
