"""Incremental calibrated-stereo excursion counter for a stationary dancer at 50 Hz."""
import numpy as np


class StandingWaveCounter:
    def __init__(self):
        self.axis_samples = []
        self.axis = None
        self.frame = -1
        self.last_pair_bounds = None
        self.reset_excursion()

    def reset_excursion(self):
        self.low = self.high = None
        self.direction = 0
        self.first = None
        self.previous_raised_frame = None
        self.first_bound = None

    def missing_packet(self):
        """Advance the capture clock, preserving at most one missing stereo tick."""
        self.frame += 1
        if self.previous_raised_frame != self.frame - 1:
            self.reset_excursion()

    def observe(self, joints):
        """Consume one capture tick. Represent missing measurements with NaNs."""
        self.frame += 1
        left, right, elbow, wrist = joints
        if self.axis is None:
            shoulder = (right - left)[:2]
            if np.isfinite(shoulder).all() and np.linalg.norm(shoulder) > 0:
                self.axis_samples.append(shoulder)
            if len(self.axis_samples) < 5:
                return None
            median = np.median(self.axis_samples, axis=0)
            norm = np.linalg.norm(median)
            if norm == 0:
                self.axis_samples.pop(0)
                return None
            self.axis = median / norm
        if not np.isfinite(joints[1:]).all() or wrist[2] <= elbow[2]:
            self.reset_excursion()
            return None
        position = (wrist - right)[:2] @ self.axis
        if self.low is None:
            self.low = self.high = position
        crossed = False
        if self.direction != 1 and position - self.low >= .08:
            self.high = position
            self.direction = 1
            crossed = True
        elif self.direction != -1 and self.high - position >= .08:
            self.low = position
            self.direction = -1
            crossed = True
        self.low = min(self.low, position)
        self.high = max(self.high, position)
        previous = self.previous_raised_frame
        self.previous_raised_frame = self.frame
        if crossed:
            bound = [previous / 50, self.frame / 50]
            if self.first is None:
                self.first = self.frame
                self.first_bound = bound
            else:
                pair = [self.first / 50, self.frame / 50]
                self.first = None
                self.last_pair_bounds = [self.first_bound, bound]
                return pair
        return None
