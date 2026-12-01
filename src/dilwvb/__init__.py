"""Reference implementation of the driver-in-the-loop wind-vehicle-bridge framework.

vehicle     13-DOF vertical subsystem and tire normal loads (Section 2.2, Appendices A.1-A.2)
tire        load-dependent cornering stiffness (Eqs. 5, 6, Fig. 3)
lateral     bicycle model in error coordinates (Eqs. 7, 9-11, Appendix A.3)
aero        wind loads on the vehicle (Eq. 8)
deck        bridge-motion input at the wheels: VIV and discrete field (Section 2.3)
wind        crosswind along the main span
cueing      motion cue, platform response and cue compensation (Sections 3.2-3.5)
simulation  Algorithm 1 run offline with a scripted driver
"""
from .aero import AeroGeometry, AeroTable, demo_table, wind_loads
from .cueing import (LATERAL, ROLL, VERTICAL, CueCompensator, PlatformModel, compensator_response,
                     fit_platform_model, motion_cue, sine_amplitude, target_response)
from .deck import DiscreteField, Roughness, VIVField, wheel_input
from .lateral import LateralModel, state_matrices
from .simulation import Record, Scenario, run_crossing
from .tire import axle_stiffness, cornering_stiffness, max_stiffness_reduction
from .vehicle import VehicleParameters, VerticalModel, sedan, system_matrices
from .wind import Crosswind

__version__ = "1.0.0"
