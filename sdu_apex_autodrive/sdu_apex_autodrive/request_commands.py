"""Select a command for each Bridge request in ROS time."""

import math


REQUEST_PERIOD_NS = 25_000_000
BRAKE = ("0.0", "0.0")


class RequestCommands:
    def __init__(self):
        self.clear()

    def clear(self):
        self.issued_ns = 0
        self.last_request_ns = 0
        self.scalar = None
        self.stages = {}

    def update(self, message, received_ns):
        stamp = message.header.stamp
        issued = stamp.sec * 1_000_000_000 + stamp.nanosec
        start = message.plan_start_ns
        steering = (message.steering_angle_rad, *message.steering_tail_rad)
        throttle = (message.throttle_normalized, *message.throttle_tail_normalized)
        limit = math.pi / 6
        if (issued <= self.issued_ns or start < 0 or len(steering) != len(throttle)
                or (start == 0 and len(steering) != 1)
                or (start and (start < issued or
                              start <= self.last_request_ns + REQUEST_PERIOD_NS // 2))
                or any(not -limit - 1e-6 <= v <= limit + 1e-6 for v in steering)
                or any(not 0.0 <= v <= 1.0 for v in throttle)):
            return
        pairs = [(str(round(max(-1.0, min(1.0, s / limit)), 3)), str(round(t, 3)))
                 for s, t in zip(steering, throttle)]
        self.issued_ns = issued
        if start == 0:
            self.scalar = (*pairs[0], received_ns)
            self.stages.clear()
        else:
            self.scalar = None
            self.stages = {epoch: stage for epoch, stage in self.stages.items()
                           if epoch < start - REQUEST_PERIOD_NS // 2}
            self.stages.update((start + i * REQUEST_PERIOD_NS, (*pair, received_ns))
                               for i, pair in enumerate(pairs))

    def select(self, request_ns):
        self.last_request_ns = request_ns
        if self.scalar and 0 <= request_ns - self.issued_ns < 2 * REQUEST_PERIOD_NS:
            return self.scalar
        right = request_ns + REQUEST_PERIOD_NS // 2
        due = [epoch for epoch in self.stages if epoch <= right]
        if due:
            latest = max(due)
            stage = self.stages[latest]
            for epoch in due:
                del self.stages[epoch]
            if request_ns - latest < REQUEST_PERIOD_NS // 2:
                return stage
        return (*BRAKE, None)
