class FixedTime:
    def __init__(self, green=30):
        self.green = green

    def request_switch(self, elapsed, current_queue, other_queue) -> bool:
        return elapsed >= self.green
