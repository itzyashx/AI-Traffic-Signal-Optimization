"""Enforces min/max green, yellow and all-red. Controllers can only REQUEST a switch."""


class SafetyController:
    def __init__(self, greens, min_green=10, max_green=60, yellow=3, all_red=2):
        self.greens = list(greens)
        self.min_green, self.max_green = min_green, max_green
        self.yellow, self.all_red = yellow, all_red
        self.phase, self.elapsed, self.stage = 0, 0, "green"

    def step(self, request_switch: bool) -> str:
        """Advance one second and return the signal state string to apply."""
        if self.stage == "green" and self.elapsed >= self.min_green and (
                request_switch or self.elapsed >= self.max_green):
            self.stage, self.elapsed = "yellow", 0
        if self.stage == "yellow" and self.elapsed >= self.yellow:
            self.stage, self.elapsed = "all_red", 0
        if self.stage == "all_red" and self.elapsed >= self.all_red:
            self.stage, self.elapsed = "green", 0
            self.phase = (self.phase + 1) % len(self.greens)
        self.elapsed += 1
        state = self.greens[self.phase]
        if self.stage == "yellow":
            return state.replace("G", "y").replace("g", "y")
        if self.stage == "all_red":
            return "r" * len(state)
        return state
