from dataclasses import dataclass


@dataclass(frozen=True)
class CouplingConfig:
    pto_efficiency: float = 0.9
    electrical_efficiency: float = 0.95
    vfd_efficiency: float = 0.97
    pump_efficiency: float = 0.82
    battery_round_trip_efficiency: float = 0.9
    battery_soc_min: float = 0.2
    battery_soc_max: float = 0.9
    battery_soc_init: float = 0.5
    ro_pump_min_kw: float = 20.0
    ro_pump_max_kw: float = 300.0


@dataclass(frozen=True)
class ROConfig:
    min_feed_pressure_bar: float = 35.0
    max_feed_pressure_bar: float = 70.0
    feed_salinity_g_per_l: float = 35.0
    target_recovery: float = 0.45
    base_specific_energy_kwh_m3: float = 3.8
    reference_flux_lmh: float = 22.0
    nominal_pressure_bar: float = 55.0
    min_turndown_fraction: float = 0.35


@dataclass(frozen=True)
class EconomicConfig:
    discount_rate: float = 0.08
    asset_lifetime_years: int = 20
    electricity_price_per_kwh: float = 0.06
    fixed_opex_fraction: float = 0.03
    membrane_replacement_fraction: float = 0.12
    pump_capex_per_kw: float = 850.0
    membrane_capex_per_m2: float = 90.0
    storage_capex_per_kwh: float = 260.0


@dataclass(frozen=True)
class OptimizationConfig:
    pump_size_kw: tuple[float, ...] = (120.0, 160.0, 200.0, 240.0, 280.0)
    membrane_area_m2: tuple[float, ...] = (400.0, 600.0, 800.0, 1000.0, 1200.0)
    storage_size_kwh: tuple[float, ...] = (0.0, 150.0, 300.0, 450.0, 600.0)
    min_load_fraction: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45)
