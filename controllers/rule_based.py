class RuleBased:
    """Switch when the red approaches hold more halted vehicles than the green ones."""

    def __init__(self, threshold=2):
        self.threshold = threshold

    def request_switch(self, elapsed, current_queue, other_queue) -> bool:
        return other_queue > current_queue + self.threshold or (current_queue == 0 and other_queue > 0)
