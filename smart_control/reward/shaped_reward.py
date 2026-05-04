"""Shaped reward function for Smart Buildings.

Extends the 3C regret-based reward with two theoretically-motivated shaping
terms that accelerate learning and produce smoother control behaviour:

1. **Potential-based reward shaping** (Ng et al., 1999)
   F(s, s') = γ·Φ(s') − Φ(s)

   where Φ(s) is the *negative* mean normalised temperature deviation across
   all zones.  Adding this term to any reward function does not change the
   optimal policy (policy-invariance guarantee), but makes the reward signal
   denser and easier to learn from.

2. **Action-smoothness penalty**
   −λ·‖Δa‖²

   penalises large control changes between consecutive steps, discouraging
   high-frequency HVAC cycling.  The penalty is computed as the squared L2
   norm of the action delta, scaled by ``action_smoothness_lambda``.

   On the first step of each episode ``_prev_action`` is None, so only the
   potential shaping term contributes.

The combined reward is:

    r_shaped = r_3C(s) + F(s, s') − λ·‖Δa‖²

where r_3C(s) is the ``SetpointEnergyCarbonRegretFunction`` value.
"""

from typing import Optional

import gin
import numpy as np

from smart_control.models.base_energy_cost import BaseEnergyCost
from smart_control.proto import smart_control_reward_pb2
from smart_control.reward.base_setpoint_energy_carbon_reward import (
    BaseSetpointEnergyCarbonRewardFunction,
)
from smart_control.utils import conversion_utils

_HOUR_SEC = 3600.0


@gin.configurable()
class ShapedRewardFunction(BaseSetpointEnergyCarbonRewardFunction):
  """3C regret reward augmented with potential shaping and action smoothness.

  Attributes:
    max_productivity_personhour_usd: Maximum productivity per person-hour ($).
    min_productivity_personhour_usd: Minimum productivity per person-hour ($).
    max_electricity_rate: Peak electrical power cap (W) for normalisation.
    max_natural_gas_rate: Peak gas power cap (W) for normalisation.
    productivity_midpoint_delta: Temperature offset at which productivity halves.
    productivity_decay_stiffness: Slope parameter for the logistic decay.
    electricity_energy_cost: Cost/carbon model for electricity.
    natural_gas_energy_cost: Cost/carbon model for natural gas.
    productivity_weight: Weight on the productivity (comfort) term.
    energy_cost_weight: Weight on the energy-cost term.
    carbon_emission_weight: Weight on the carbon-emission term.
    potential_shaping_gamma: Discount factor γ used in Φ shaping (typically
      matches the agent's discount factor).
    action_smoothness_lambda: λ coefficient on the action-change penalty.
      Set to 0.0 to disable.
    heating_setpoint_kelvin: Heating setpoint used in Φ (Kelvin).
    cooling_setpoint_kelvin: Cooling setpoint used in Φ (Kelvin).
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
      productivity_weight: float = 0.2,
      energy_cost_weight: float = 0.4,
      carbon_emission_weight: float = 0.4,
      potential_shaping_gamma: float = 0.99,
      action_smoothness_lambda: float = 0.01,
      heating_setpoint_kelvin: float = 294.0,
      cooling_setpoint_kelvin: float = 297.0,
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
    self._productivity_weight = productivity_weight
    self._energy_cost_weight = energy_cost_weight
    self._carbon_emission_weight = carbon_emission_weight
    self._gamma = potential_shaping_gamma
    self._lambda = action_smoothness_lambda
    self._heating_setpoint = heating_setpoint_kelvin
    self._cooling_setpoint = cooling_setpoint_kelvin

    # Stateful tracking across steps
    self._prev_potential: Optional[float] = None
    self._prev_action: Optional[np.ndarray] = None

    if max_productivity_personhour_usd <= min_productivity_personhour_usd:
      raise ValueError(
          'max_productivity_personhour_usd must be greater than '
          'min_productivity_personhour_usd.'
      )

  # ------------------------------------------------------------------
  # State reset
  # ------------------------------------------------------------------

  def reset(self):
    """Resets intra-episode state.  Call at the start of every episode."""
    self._prev_potential = None
    self._prev_action = None

  # ------------------------------------------------------------------
  # Potential function Φ(s)
  # ------------------------------------------------------------------

  def _compute_potential(
      self, reward_info: smart_control_reward_pb2.RewardInfo
  ) -> float:
    """Φ(s) = −mean(normalised temperature deviation across zones).

    The deviation is measured as the signed distance from the deadband
    [heating_setpoint, cooling_setpoint], normalised by the midpoint delta
    so that the value is in a consistent range regardless of building size.

    Args:
      reward_info: Current step reward info proto.

    Returns:
      A float in (−∞, 0]; equals 0 when all zones are inside the deadband.
    """
    total_dev = 0.0
    num_zones = 0
    for zid in reward_info.zone_reward_infos:
      z = reward_info.zone_reward_infos[zid]
      temp = z.zone_air_temperature
      if temp < self._heating_setpoint:
        dev = (self._heating_setpoint - temp) / max(
            self._productivity_midpoint_delta, 1e-6
        )
      elif temp > self._cooling_setpoint:
        dev = (temp - self._cooling_setpoint) / max(
            self._productivity_midpoint_delta, 1e-6
        )
      else:
        dev = 0.0
      total_dev += dev
      num_zones += 1

    mean_dev = total_dev / max(num_zones, 1)
    return -mean_dev  # Φ ≤ 0; closer to 0 = better

  # ------------------------------------------------------------------
  # Action smoothness penalty
  # ------------------------------------------------------------------

  def _action_smoothness_penalty(
      self, current_action: Optional[np.ndarray]
  ) -> float:
    """Returns λ·‖Δa‖² if a previous action is stored, else 0."""
    if self._prev_action is None or current_action is None:
      return 0.0
    delta = np.asarray(current_action, dtype=np.float32) - np.asarray(
        self._prev_action, dtype=np.float32
    )
    return float(self._lambda * np.dot(delta, delta))

  # ------------------------------------------------------------------
  # Core reward computation
  # ------------------------------------------------------------------

  def compute_reward(
      self,
      reward_info: smart_control_reward_pb2.RewardInfo,
      current_action: Optional[np.ndarray] = None,
  ) -> smart_control_reward_pb2.RewardResponse:
    """Returns the shaped reward for the current building state.

    Args:
      reward_info: RewardInfo proto from the environment.
      current_action: Optional flat numpy array of the agent's current action,
        used to compute the smoothness penalty.  If None the penalty is 0.

    Returns:
      A RewardResponse proto with agent_reward_value set to the shaped reward.
    """
    start_time = conversion_utils.proto_to_pandas_timestamp(
        reward_info.start_timestamp
    )
    end_time = conversion_utils.proto_to_pandas_timestamp(
        reward_info.end_timestamp
    )
    delta_time_sec = (end_time - start_time).total_seconds()

    # ---- 3C base reward ----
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

    weight_sum = (
        self._productivity_weight
        + self._energy_cost_weight
        + self._carbon_emission_weight
    )
    base_reward = (
        normalized_productivity_regret * self._productivity_weight
        - normalized_energy_cost * self._energy_cost_weight
        - normalized_carbon_emission * self._carbon_emission_weight
    ) / weight_sum

    # ---- Potential-based shaping ----
    current_potential = self._compute_potential(reward_info)
    if self._prev_potential is not None:
      shaping_bonus = self._gamma * current_potential - self._prev_potential
    else:
      shaping_bonus = 0.0

    # ---- Action smoothness penalty ----
    smoothness_penalty = self._action_smoothness_penalty(current_action)

    # ---- Combine ----
    shaped_reward = base_reward + shaping_bonus - smoothness_penalty

    # Update state for next step
    self._prev_potential = current_potential
    self._prev_action = (
        np.asarray(current_action, dtype=np.float32)
        if current_action is not None
        else None
    )

    # Build response proto
    response = smart_control_reward_pb2.RewardResponse()
    response.productivity_reward = actual_productivity
    response.electricity_energy_cost = actual_elec_cost
    response.natural_gas_energy_cost = actual_gas_cost
    response.carbon_emitted = actual_elec_carbon + actual_gas_carbon
    response.productivity_weight = self._productivity_weight
    response.energy_cost_weight = self._energy_cost_weight
    response.carbon_emission_weight = self._carbon_emission_weight
    response.total_occupancy = total_occupancy
    response.normalized_productivity_regret = normalized_productivity_regret
    response.normalized_energy_cost = normalized_energy_cost
    response.normalized_carbon_emission = normalized_carbon_emission
    response.start_timestamp.CopyFrom(reward_info.start_timestamp)
    response.end_timestamp.CopyFrom(reward_info.end_timestamp)
    response.agent_reward_value = shaped_reward

    return response
