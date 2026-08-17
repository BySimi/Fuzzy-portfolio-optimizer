import numpy as np

class MilestoneEngine:
    def __init__(self, milestone_name: str, target_capital: float, target_years: int):
        self.milestone_name = milestone_name
        self.target_capital = target_capital
        self.target_years = target_years

    def calculate_dynamic_gamma(self, current_year: int, base_gamma: float = 1.0) -> float:
        """
        Calculates dynamic risk-aversion gamma as time-to-milestone (T - t) decreases.
        As (T - t) approaches 0, gamma rises rapidly, enforcing capital preservation.
        """
        time_remaining = max(1, self.target_years - current_year)
        # Time-decay penalty multiplier
        decay_factor = 10.0 / time_remaining
        dynamic_gamma = base_gamma + decay_factor
        return dynamic_gamma

    def check_funding_gap(self, current_wealth: float) -> float:
        """Computes current capital shortfall relative to the target milestone."""
        return max(0.0, self.target_capital - current_wealth)