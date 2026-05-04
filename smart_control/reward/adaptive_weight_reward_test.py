"""Tests for AdaptiveWeightRewardFunction."""

import unittest
from unittest import mock

import pandas as pd

from smart_control.models.base_energy_cost import BaseEnergyCost
from smart_control.proto import smart_control_reward_pb2
from smart_control.reward.adaptive_weight_reward import (
    AdaptiveWeightRewardFunction,
    _smooth_step,
)
from smart_control.utils import conversion_utils


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

class _TestEnergyCost(BaseEnergyCost):
  """Fixed-rate energy cost/carbon model for testing."""

  def __init__(self, usd_per_kwh: float = 0.05, kg_per_kwh: float = 0.01):
    self._energy_price = usd_per_kwh / 3600.0 / 1000.0
    self._carbon_rate = kg_per_kwh / 3600.0 / 1000.0

  def cost(self, start_time, end_time, energy_rate):
    dt = (end_time - start_time).total_seconds()
    return self._energy_price * energy_rate * dt

  def carbon(self, start_time, end_time, energy_rate):
    dt = (end_time - start_time).total_seconds()
    return self._carbon_rate * energy_rate * dt


def _make_reward_info(
    zone_air_temperature: float = 295.0,
    average_occupancy: float = 5.0,
    blower_electrical_energy_rate: float = 800.0,
    air_conditioning_electrical_energy_rate: float = 2000.0,
    natural_gas_heating_energy_rate: float = 5000.0,
    pump_electrical_energy_rate: float = 250.0,
) -> smart_control_reward_pb2.RewardInfo:
  """Builds a minimal RewardInfo proto for use in tests."""
  info = smart_control_reward_pb2.RewardInfo()
  info.agent_id = 'test_agent'
  info.scenario_id = 'test_scenario'
  info.start_timestamp.CopyFrom(
      conversion_utils.pandas_to_proto_timestamp(
          pd.Timestamp('2023-07-06 09:00:00-07:00')
      )
  )
  info.end_timestamp.CopyFrom(
      conversion_utils.pandas_to_proto_timestamp(
          pd.Timestamp('2023-07-06 09:05:00-07:00')
      )
  )

  zone_info = smart_control_reward_pb2.RewardInfo.ZoneRewardInfo()
  zone_info.heating_setpoint_temperature = 294.0
  zone_info.cooling_setpoint_temperature = 297.0
  zone_info.zone_air_temperature = zone_air_temperature
  zone_info.average_occupancy = average_occupancy
  zone_info.air_flow_rate_setpoint = 0.013
  zone_info.air_flow_rate = 0.012
  info.zone_reward_infos['0,0'].CopyFrom(zone_info)
  info.zone_reward_infos['1,1'].CopyFrom(zone_info)

  air_handler_info = smart_control_reward_pb2.RewardInfo.AirHandlerRewardInfo()
  air_handler_info.blower_electrical_energy_rate = blower_electrical_energy_rate
  air_handler_info.air_conditioning_electrical_energy_rate = (
      air_conditioning_electrical_energy_rate
  )
  info.air_handler_reward_infos['air_handler_0'].CopyFrom(air_handler_info)

  boiler_info = smart_control_reward_pb2.RewardInfo.BoilerRewardInfo()
  boiler_info.natural_gas_heating_energy_rate = natural_gas_heating_energy_rate
  boiler_info.pump_electrical_energy_rate = pump_electrical_energy_rate
  info.boiler_reward_infos['boiler_0'].CopyFrom(boiler_info)

  return info


def _make_adaptive_reward(**kwargs):
  """Creates an AdaptiveWeightRewardFunction with test-friendly defaults."""
  defaults = dict(
      max_productivity_personhour_usd=300.0,
      min_productivity_personhour_usd=100.0,
      max_electricity_rate=160_000.0,
      max_natural_gas_rate=400_000.0,
      productivity_midpoint_delta=0.5,
      productivity_decay_stiffness=4.3,
      electricity_energy_cost=_TestEnergyCost(0.05, 0.01),
      natural_gas_energy_cost=_TestEnergyCost(0.05, 0.01),
      peak_start_hour=8.0,
      peak_end_hour=18.0,
      ramp_hours=1.0,
      time_zone='US/Pacific',
  )
  defaults.update(kwargs)
  return AdaptiveWeightRewardFunction(**defaults)


# ---------------------------------------------------------------------------
# Tests for the smooth-step utility
# ---------------------------------------------------------------------------

class SmoothStepTest(unittest.TestCase):

  def test_boundary_zero(self):
    self.assertAlmostEqual(_smooth_step(0.0), 0.0)

  def test_boundary_one(self):
    self.assertAlmostEqual(_smooth_step(1.0), 1.0)

  def test_midpoint(self):
    self.assertAlmostEqual(_smooth_step(0.5), 0.5)

  def test_clamps_below_zero(self):
    self.assertAlmostEqual(_smooth_step(-5.0), 0.0)

  def test_clamps_above_one(self):
    self.assertAlmostEqual(_smooth_step(2.0), 1.0)

  def test_monotonically_increasing(self):
    vals = [_smooth_step(x / 10.0) for x in range(11)]
    self.assertEqual(vals, sorted(vals))

  def test_symmetry(self):
    # smooth_step(x) + smooth_step(1-x) == 1 for cubic Hermite
    for x in [0.1, 0.3, 0.5, 0.7, 0.9]:
      self.assertAlmostEqual(_smooth_step(x) + _smooth_step(1.0 - x), 1.0,
                             places=10)


# ---------------------------------------------------------------------------
# Tests for the weight schedule logic
# ---------------------------------------------------------------------------

class AdaptiveWeightScheduleTest(unittest.TestCase):

  def setUp(self):
    self.fn = _make_adaptive_reward()

  def test_peak_fraction_deep_inside_peak(self):
    # Hour 13 is well inside peak window [8, 18]
    frac = self.fn._peak_fraction(13.0)
    self.assertAlmostEqual(frac, 1.0, places=3)

  def test_peak_fraction_deep_offpeak(self):
    # Hour 2 is well outside peak window
    frac = self.fn._peak_fraction(2.0)
    self.assertAlmostEqual(frac, 0.0, places=3)

  def test_peak_fraction_at_ramp_midpoint(self):
    # The rise ramp runs from (peak_start - ramp_hours)=7.0 to peak_start=8.0.
    # Hour 7.5 is exactly midway through this ramp, so frac should be in (0, 1).
    frac = self.fn._peak_fraction(7.5)
    self.assertGreater(frac, 0.0)
    self.assertLess(frac, 1.0)

  def test_weights_sum_close_to_one_at_peak(self):
    prod_w, energy_w, carbon_w = self.fn._get_weights(13.0)
    self.assertAlmostEqual(prod_w + energy_w + carbon_w, 1.0, places=5)

  def test_weights_sum_close_to_one_at_offpeak(self):
    prod_w, energy_w, carbon_w = self.fn._get_weights(2.0)
    self.assertAlmostEqual(prod_w + energy_w + carbon_w, 1.0, places=5)

  def test_weights_sum_close_to_one_at_ramp(self):
    prod_w, energy_w, carbon_w = self.fn._get_weights(8.5)
    self.assertAlmostEqual(prod_w + energy_w + carbon_w, 1.0, places=5)

  def test_comfort_weight_higher_during_peak(self):
    peak_prod_w, _, _ = self.fn._get_weights(13.0)
    offpeak_prod_w, _, _ = self.fn._get_weights(2.0)
    self.assertGreater(peak_prod_w, offpeak_prod_w)

  def test_energy_weight_higher_during_offpeak(self):
    _, peak_energy_w, _ = self.fn._get_weights(13.0)
    _, offpeak_energy_w, _ = self.fn._get_weights(2.0)
    self.assertLess(peak_energy_w, offpeak_energy_w)


# ---------------------------------------------------------------------------
# Tests for compute_reward
# ---------------------------------------------------------------------------

class AdaptiveWeightComputeRewardTest(unittest.TestCase):

  def setUp(self):
    self.fn = _make_adaptive_reward()

  def test_reward_is_finite(self):
    info = _make_reward_info()
    response = self.fn.compute_reward(info)
    self.assertTrue(
        -10.0 <= response.agent_reward_value <= 1.0,
        msg=f'Reward out of expected range: {response.agent_reward_value}',
    )

  def test_reward_response_has_timestamps(self):
    info = _make_reward_info()
    response = self.fn.compute_reward(info)
    self.assertEqual(
        response.start_timestamp, info.start_timestamp
    )
    self.assertEqual(
        response.end_timestamp, info.end_timestamp
    )

  def test_reward_with_zero_occupancy_does_not_crash(self):
    info = _make_reward_info(average_occupancy=0.0)
    response = self.fn.compute_reward(info)
    # With zero occupancy, productivity term is 0
    self.assertIsNotNone(response.agent_reward_value)

  def test_productivity_reward_stored_in_response(self):
    info = _make_reward_info(zone_air_temperature=295.5)  # inside deadband
    response = self.fn.compute_reward(info)
    self.assertGreater(response.productivity_reward, 0.0)

  def test_energy_cost_stored_in_response(self):
    info = _make_reward_info(blower_electrical_energy_rate=5000.0)
    response = self.fn.compute_reward(info)
    self.assertGreaterEqual(response.electricity_energy_cost, 0.0)

  def test_carbon_emitted_stored_in_response(self):
    info = _make_reward_info(natural_gas_heating_energy_rate=10000.0)
    response = self.fn.compute_reward(info)
    self.assertGreater(response.carbon_emitted, 0.0)

  def test_in_setpoint_beats_out_of_setpoint(self):
    """Reward inside deadband should be higher than outside."""
    inside_info = _make_reward_info(zone_air_temperature=295.0)  # inside
    outside_info = _make_reward_info(zone_air_temperature=280.0)  # cold

    inside_response = self.fn.compute_reward(inside_info)
    outside_response = self.fn.compute_reward(outside_info)

    self.assertGreater(
        inside_response.agent_reward_value,
        outside_response.agent_reward_value,
    )


# ---------------------------------------------------------------------------
# Tests for validation
# ---------------------------------------------------------------------------

class AdaptiveWeightValidationTest(unittest.TestCase):

  def test_invalid_productivity_bounds_raises(self):
    with self.assertRaises(ValueError):
      _make_adaptive_reward(
          max_productivity_personhour_usd=50.0,
          min_productivity_personhour_usd=200.0,  # min > max
      )

  def test_equal_productivity_bounds_raises(self):
    with self.assertRaises(ValueError):
      _make_adaptive_reward(
          max_productivity_personhour_usd=100.0,
          min_productivity_personhour_usd=100.0,  # equal
      )


if __name__ == '__main__':
  unittest.main()
