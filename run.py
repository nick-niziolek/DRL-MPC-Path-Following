"""
Build the SUAS from config.yaml, trimmed at the configured speed and altitude.

    python run.py [--config config.yaml]
"""

import argparse

import numpy as np
import yaml

from SUAS import SUAS, AircraftParameters, Trim, trim_straight_level, ttwistor, ttwistor_corr

AIRFRAMES = {"ttwistor": ttwistor, "ttwistor_corr": ttwistor_corr}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_trim(config: dict) -> tuple[AircraftParameters, Trim]:
    """Straight-and-level (or constant-gamma) trim at the initial speed and
    altitude."""
    init = config["initial"]
    params = AIRFRAMES[config["aircraft"]["name"]]()
    trim = trim_straight_level(
        params,
        Va=init["speed"],
        altitude=init["altitude"],
        gamma=np.radians(init["flight_path_angle"]),
    )
    if trim.residual > 1e-6:
        print(f"WARNING: trim did not converge (residual {trim.residual:.2e})")
    return params, trim


def make_suas(
    config: dict,
    trim: tuple[AircraftParameters, Trim] | None = None,
    north: float | None = None,
    east: float | None = None,
    heading: float | None = None,
) -> SUAS:
    """The trimmed SUAS (from make_trim, or `trim` if given) at the initial
    position and heading; north/east (m) and heading (rad) override them."""
    ac, init, wind, sim = (
        config["aircraft"],
        config["initial"],
        config["wind"],
        config["simulation"],
    )
    params, trim = make_trim(config) if trim is None else trim
    return SUAS.from_trim(
        trim,
        position=[
            init["north"] if north is None else north,
            init["east"] if east is None else east,
            -init["altitude"],
        ],
        heading=np.radians(init["heading"]) if heading is None else heading,
        params=params,
        wind=[wind["north"], wind["east"], wind["down"]],
        integration_dt=sim["integration_dt"],
        clip_surfaces=ac["clip_surfaces"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    uas = make_suas(config)

    Va, _, alpha = uas.air_data
    de, da, dr, dt = uas.surfaces
    print(f"{uas.params.name}: Va={Va:.2f} m/s, alpha={np.degrees(alpha):.2f} deg")
    print(
        f"trim surfaces: de={np.degrees(de):.2f} deg, da={np.degrees(da):.2f} deg, "
        f"dr={np.degrees(dr):.2f} deg, dt={dt:.3f}"
    )
    print(f"state: {np.array2string(uas.state, precision=3, suppress_small=True)}")


if __name__ == "__main__":
    main()
