"""Adaptive-weight reward function for Smart Buildings.

Extends the 3C (Comfort–Cost–Carbon) baseline reward by making the
weighting coefficients a smooth function of time-of-day and occupancy.

Motivation
----------
A fixed-weight 3C reward treats comfort, energy cost, and carbon emission as
equally important throughout the day.  In practice:

* **During business hours (occupied)** thermal comfort directly affects
  worker productivity, so the comfort weight should be higher.
* **Off-peak / unoccupied** periods have lower marginal value for comfort,
  so energy and carbon weights can be increased to push the agent toward
  pre-conditioning strategies and lower-cost operation.

Weight Schedule
---------------
Weights transition smoothly via a linear ramp over a configurable window
around the occupancy boundaries, avoiding sudden gradient discontinuities.

The reward formula remains the same as SetpointEnergyCarbonRegretFunction:

    r = [u(t)·(Δproductivity/Δprod_max)
         - v(t)·(cost / cost_max)
         - w(t)·(carbon / carbon_max)] / [u(t) + v(t) + w(t)]

where u, v, w are now time-varying scalars in [min_weight, max_weight].
"""

import gin

from smart_control.models.base_energy_cost import BaseEnergyCost
from smart_control.proto import smart_control_reward_pb2
from smart_control.reward.base_setpoint_energy_carbon_reward import (
    BaseSetpointEnergyCarbonRewardFunction,
)
from smart_control.utils import conversion_utils

_HOUR_SEC = 3600.0


def _smooth_step(x: float) -> float:
  """Hermite smooth-step: maps x in [0, 1] → [0, 1] with zero derivatives.

  Uses the cubic 3x²−2x³ polynomial so that transitions are C¹ continuous,
  preventing sharp kinks in the weight schedule.
  """
  x = max(0.0, min(1.0, x))
  return x * x * (3.0 - 2.0 * x)


@gin.configurable()
class AdaptiveWeightRewardFunction(BaseSetpointEnergyCarbonRewardFunction):
  """3C reward with time-of-day and occupancy adaptive weights.

  Attributes:
    max_productivity_personhour_usd: Maximum productivity per person-hour ($).
    min_productivity_personhour_usd: Minimum productivity per person-hour ($).
    max_electricity_rate: Peak electrical power cap (W) for normalisation.
    max_natural_gas_rate: Peak gas power cap (W) for normalisation.
    productivity_midpoint_delta: Temp offset at which productivity halves (K).
    productivity_decay_stiffness: Slope parameter for the logistic decay.
    electricity_energy_cost: Cost/carbon model for electricity.
    natural_gas_energy_cost: Cost/carbon model for natural gas.
    peak_productivity_weight: Productivity weight during peak occupied hours.
    peak_energy_cost_weight: Energy weight during peak hours.
    peak_carbon_emission_weight: Carbon weight during peak hours.
    offpeak_productivity_weight: Productivity weight during off-peak hours.
    offpeak_energy_cost_weight: Energy weight during off-peak hours.
    offpeak_carbon_emission_weight: Carbon weight during off-peak hours.
    peak_start_hour: Hour (0–23) when the "occupied/peak" period starts.
    peak_end_hour: Hour (0–23) when the "occupied/peak" period ends.
    ramp_hours: Width of the smooth transition window (hours) around each edge.
    time_zone: IANA time-zone string used to compute local hour-of-day.
  """

  @gin.configurable()
  def __init__(
      self,
      max_productivity_personhour_usd: float,
      min_productivity_personhour_usd: float,
      max_electricity_rate: float,
      max_natural_gas_rate: float,
      productivity_midpoint_delta: float,
      productivity_decay_stiffness: float,
      electricity_energy_cost: BaseEnergyCost,
      natural_gas_energy_cost: BaseEnergyCost,
      # Peak (occupied) weights
      peak_productivity_weight: float = 0.6,
      peak_energy_cost_weight: float = 0.2,
      peak_carbon_emission_weight: float = 0.2,
      # Off-peak (unoccupied) weights
      offpeak_productivity_weight: float = 0.1,
      offpeak_energy_cost_weight: float = 0.45,
      offpeak_carbon_emission_weight: float = 0.45,
      # Schedule
      peak_start_hour: float = 8.0,
      peak_end_hour: float = 18.0,
      ramp_hours: float = 1.0,
      time_zone: str = 'US/Pacific',
  ):
    super().__init__(
        max_productivity_personhour_usd=max_productivity_personhour_usd,
        productivity_midpoint_delta=productivity_midpoint_delta,
        productivity_decay_stiffness=productivity_decay_stiffness,
    )
    self._min_productivity_personhour_usd = min_productivity_personhour_usd
    self._max_electricity_rate = max_electricity_rate
    self._max_natural_gas_rate = max_natural_gas_rate
    self._electricity_energy_cost = electricity_energy_cost
    self._natural_gas_energy_cost = natural_gas_energy_cost

    # Weight pair: (peak, offpeak)
    self._peak_weights = (
        peak_productivity_weight,
        peak_energy_cost_weight,
        peak_carbon_emission_weight,
    )
    self._offpeak_weights = (
        offpeak_productivity_weight,
        offpeak_energy_cost_weight,
        offpeak_carbon_emission_weight,
    )
    self._peak_start_hour = peak_start_hour
    self._peak_end_hour = peak_end_hour
    self._ramp_hours = max(ramp_hours, 1e-6)
    self._time_zone = time_zone

    if max_productivity_personhour_usd <= min_productivity_personhour_usd:
      raise ValueError(
          'max_productivity_personhour_usd must be greater than '
          'min_productivity_personhour_usd.'
      )

  # ------------------------------------------------------------------
  # Weight computation
  # ------------------------------------------------------------------

  def _peak_fraction(self, hour_of_day: float) -> float:
    """Returns the fraction [0, 1] of 'peak' at the given local hour.

    0 = fully off-peak, 1 = fully peak.  Transitions are smooth over
    ``ramp_hours`` on each side of the peak window boundaries.
    """
    r = self._ramp_hours
    start = self._peak_start_hour
    end = self._peak_end_hour

    # Ramp up from 0→1 around peak_start_hour
    rise = _smooth_step((hour_of_day - (start - r)) / r)
    # Ramp down from 1→0 around peak_end_hour
    fall = _smooth_step(((end + r) - hour_of_day) / r)

    return max(0.0, min(rise, fall))

  def _get_weights(self, hour_of_day: float):
    """Returns (prod_w, energy_w, carbon_w) for the given local hour."""
    alpha = self._peak_fraction(hour_of_day)
    pk = self._peak_weights
    op = self._offpeak_weights
    prod_w = alpha * pk[0] + (1.0 - alpha) * op[0]
    energy_w = alpha * pk[1] + (1.0 - alpha) * op[1]
    carbon_w = alpha * pk[2] + (1.0 - alpha) * op[2]
    return prod_w, energy_w, carbon_w

  # ------------------------------------------------------------------
  # Reward computation
  # ------------------------------------------------------------------

  def compute_reward(
      self, reward_info: smart_control_reward_pb2.RewardInfo
  ) -> smart_control_reward_pb2.RewardResponse:
    """Returns the adaptive-weighted reward for the current building state."""
    start_time = conversion_utils.proto_to_pandas_timestamp(
        reward_info.start_timestamp
    )
    end_time = conversion_utils.proto_to_pandas_timestamp(
        reward_info.end_timestamp
    )
    delta_time_sec = (end_time - start_time).total_seconds()

    # Convert to local time to determine hour-of-day
    local_start = start_time.tz_convert(self._time_zone)
    hour_of_day = local_start.hour + local_start.minute / 60.0

    prod_w, energy_w, carbon_w = self._get_weights(hour_of_day)

    actual_productivity, total_occupancy = self._sum_zone_productivities(
        reward_info
    )

    max_productivity = (
        self._max_productivity_personhour_usd
        * total_occupancy
        * delta_time_sec
        / _HOUR_SEC
    )
    min_productivity = (
        self._min_productivity_personhour_usd
        * total_occupancy
        * delta_time_sec
        / _HOUR_SEC
    )
    actual_productivity = max(actual_productivity, min_productivity)

    if total_occupancy > 0.0 and max_productivity > min_productivity:
      normalized_productivity_regret = (
          actual_productivity - min_productivity
      ) / (max_productivity - min_productivity) - 1.0
    else:
      normalized_productivity_regret = 0.0

    capped_elec = min(
        self._sum_electricity_energy_rate(reward_info),
        self._max_electricity_rate,
    )
    capped_gas = min(
        self._sum_natural_gas_energy_rate(reward_info),
        self._max_natural_gas_rate,
    )

    actual_elec_cost = self._electricity_energy_cost.cost(
        start_time=start_time, end_time=end_time, energy_rate=capped_elec
    )
    max_elec_cost = self._electricity_energy_cost.cost(
        start_time=start_time,
        end_time=end_time,
        energy_rate=self._max_electricity_rate,
    )
    actual_elec_carbon = self._electricity_energy_cost.carbon(
        start_time=start_time, end_time=end_time, energy_rate=capped_elec
    )
    max_elec_carbon = self._electricity_energy_cost.carbon(
        start_time=start_time,
        end_time=end_time,
        energy_rate=self._max_electricity_rate,
    )

    actual_gas_cost = self._natural_gas_energy_cost.cost(
        start_time=start_time, end_time=end_time, energy_rate=capped_gas
    )
    max_gas_cost = self._natural_gas_energy_cost.cost(
        start_time=start_time,
        end_time=end_time,
        energy_rate=self._max_natural_gas_rate,
    )
    actual_gas_carbon = self._natural_gas_energy_cost.carbon(
        start_time=start_time, end_time=end_time, energy_rate=capped_gas
    )
    max_gas_carbon = self._natural_gas_energy_cost.carbon(
        start_time=start_time,
        end_time=end_time,
        energy_rate=self._max_natural_gas_rate,
    )

    max_total_cost = max_elec_cost + max_gas_cost
    max_total_carbon = max_elec_carbon + max_gas_carbon

    normalized_energy_cost = (
        (actual_elec_cost + actual_gas_cost) / max_total_cost
        if max_total_cost > 0.0
        else 0.0
    )
    normalized_carbon_emission = (
        (actual_elec_carbon + actual_gas_carbon) / max_total_carbon
        if max_total_carbon > 0.0
        else 0.0
    )

    response = smart_control_reward_pb2.RewardResponse()
    response.productivity_reward = actual_productivity
    response.electricity_energy_cost = actual_elec_cost
    response.natural_gas_energy_cost = actual_gas_cost
    response.carbon_emitted = actual_elec_carbon + actual_gas_carbon

    # Store adaptive weights in the proto fields for logging
    response.productivity_weight = prod_w
    response.energy_cost_weight = energy_w
    response.carbon_emission_weight = carbon_w
    response.total_occupancy = total_occupancy
    response.normalized_productivity_regret = normalized_productivity_regret
    response.normalized_energy_cost = normalized_energy_cost
    response.normalized_carbon_emission = normalized_carbon_emission
    response.start_timestamp.CopyFrom(reward_info.start_timestamp)
    response.end_timestamp.CopyFrom(reward_info.end_timestamp)

    weight_sum = prod_w + energy_w + carbon_w
    raw_reward = (
        normalized_productivity_regret * prod_w
        - normalized_energy_cost * energy_w
        - normalized_carbon_emission * carbon_w
    )
    response.agent_reward_value = raw_reward / weight_sum

    return response
