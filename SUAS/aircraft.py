"""
Fixed-wing aircraft parameter sets.

Python port of matlab/ttwistor.m and matlab/InertiaTerms.m. Field names
match the MATLAB `aircraft_parameters` struct so values can be
cross-checked line for line. All quantities are SI.
"""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

G = 9.81


@dataclass(frozen=True)
class AircraftParameters:
    """Geometry, mass, inertia, nondimensional aero coefficients and
    control-surface limits.

    Derived quantities (W, AR, e, CD0, K1, inertia matrix, Gamma_1..8 and
    the Cp*/Cr* lateral combinations) are properties, computed the same
    way ttwistor.m computes them.
    """

    # Geometry / mass
    S: float
    b: float
    c: float
    m: float
    # Inertia (kg m^2)
    Ix: float
    Iy: float
    Iz: float
    Ixz: float
    # Drag polar  CD = CDmin + K (CL - CLmin)^2
    CDmin: float
    CLmin: float
    K: float
    # Propulsion (Beard & McLain model, zero thrust at zero throttle)
    Sprop: float
    Cprop: float
    kmotor: float
    # Zero-alpha terms
    CL0: float
    Cm0: float
    # Longitudinal derivatives
    CLalpha: float
    Cmalpha: float
    CLq: float
    Cmq: float
    # Lateral-directional derivatives
    CYbeta: float
    Clbeta: float
    Cnbeta: float
    CYp: float
    Clp: float
    Cnp: float
    CYr: float
    Clr: float
    Cnr: float
    # Control derivatives
    CLde: float
    Cmde: float
    CYda: float
    Clda: float
    Cnda: float
    CYdr: float
    Cldr: float
    Cndr: float
    # Zero-beta lateral terms (zero for a symmetric airframe)
    CY0: float = 0.0
    Cl0: float = 0.0
    Cn0: float = 0.0
    # Control-surface limits (rad); throttle is always [0, 1]. Defaults
    # from CalculateControlGainsSimpleSLC_Nondim_Ttwistor.m.
    max_de: float = np.radians(20.0)
    max_da: float = np.radians(30.0)
    max_dr: float = np.radians(30.0)
    g: float = G
    name: str = field(default="aircraft", compare=False)

    @property
    def W(self) -> float:
        return self.m * self.g

    @property
    def AR(self) -> float:
        return self.b * self.b / self.S

    @property
    def e(self) -> float:
        """Oswald efficiency implied by K."""
        return 1.0 / (self.K * self.AR * np.pi)

    @property
    def CD0(self) -> float:
        return self.CDmin + self.K * self.CLmin**2

    @property
    def K1(self) -> float:
        return -2.0 * self.K * self.CLmin

    @property
    def inertia_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.Ix, 0.0, -self.Ixz],
                [0.0, self.Iy, 0.0],
                [-self.Ixz, 0.0, self.Iz],
            ]
        )

    @property
    def surface_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) bounds on [de, da, dr, dt]."""
        hi = np.array([self.max_de, self.max_da, self.max_dr, 1.0])
        lo = np.array([-self.max_de, -self.max_da, -self.max_dr, 0.0])
        return lo, hi

    @cached_property
    def inertia_terms(self) -> np.ndarray:
        """Gamma_1..Gamma_8 (InertiaTerms.m), as a length-8 array."""
        Jx, Jy, Jz, Jxz = self.Ix, self.Iy, self.Iz, self.Ixz
        gam = Jx * Jz - Jxz**2
        return np.array(
            [
                Jxz * (Jx - Jy + Jz) / gam,
                (Jz * (Jz - Jy) + Jxz**2) / gam,
                Jz / gam,
                Jxz / gam,
                (Jz - Jx) / Jy,
                Jxz / Jy,
                ((Jx - Jy) * Jx + Jxz**2) / gam,
                Jx / gam,
            ]
        )

    def _roll(self, Cl: float, Cn: float) -> float:
        gam = self.inertia_terms
        return gam[2] * Cl + gam[3] * Cn

    def _yaw(self, Cl: float, Cn: float) -> float:
        gam = self.inertia_terms
        return gam[3] * Cl + gam[7] * Cn

    # Inertia-coupled roll (Cp*) and yaw (Cr*) coefficients used by the
    # linear models — ttwistor.m "Additional terms needed for linear models".
    @property
    def Cp0(self) -> float:
        return self._roll(self.Cl0, self.Cn0)

    @property
    def Cpbeta(self) -> float:
        return self._roll(self.Clbeta, self.Cnbeta)

    @property
    def Cpp(self) -> float:
        return self._roll(self.Clp, self.Cnp)

    @property
    def Cpr(self) -> float:
        return self._roll(self.Clr, self.Cnr)

    @property
    def Cpda(self) -> float:
        return self._roll(self.Clda, self.Cnda)

    @property
    def Cpdr(self) -> float:
        return self._roll(self.Cldr, self.Cndr)

    @property
    def Cr0(self) -> float:
        return self._yaw(self.Cl0, self.Cn0)

    @property
    def Crbeta(self) -> float:
        return self._yaw(self.Clbeta, self.Cnbeta)

    @property
    def Crp(self) -> float:
        return self._yaw(self.Clp, self.Cnp)

    @property
    def Crr(self) -> float:
        return self._yaw(self.Clr, self.Cnr)

    @property
    def Crda(self) -> float:
        return self._yaw(self.Clda, self.Cnda)

    @property
    def Crdr(self) -> float:
        return self._yaw(self.Cldr, self.Cndr)

    def with_overrides(self, **kwargs) -> "AircraftParameters":
        """Copy with some coefficients replaced, e.g. for sensitivity studies
        or domain randomisation."""
        return replace(self, **kwargs)


def ttwistor() -> AircraftParameters:
    """University of Colorado Ttwistor UAS (twin-engine Tempest) — ttwistor.m.

    Derivatives from AVL, inertias from a Solidworks model of the Tempest,
    drag/engine refits from CFD by Roger Laurence, with Cmde and Clda
    adjusted by Eric Frew (5/8/15). If used for published work, cite:
    Roadman, Elston, Argrow & Frew, "Mission Performance of the Tempest UAS
    in Supercell Storms", AIAA Journal of Aircraft, 2012.
    """
    slugft2_to_kgm2 = 14.5939 / (3.2804 * 3.2804)
    lb_in2_to_kgm2 = slugft2_to_kgm2 / 12**2 / 32.2
    return AircraftParameters(
        name="ttwistor",
        S=0.6282,
        b=3.067,
        c=0.208,
        m=5.74,
        Ix=lb_in2_to_kgm2 * 4106,
        Iy=lb_in2_to_kgm2 * 3186,
        Iz=lb_in2_to_kgm2 * 7089,
        Ixz=lb_in2_to_kgm2 * 323.5,
        CDmin=0.0240,
        CLmin=0.2052,
        K=0.0549,
        Sprop=0.0707,
        Cprop=1.0,
        kmotor=30.0,
        CL0=0.2219,
        Cm0=0.0519,
        CLalpha=6.196683,
        Cmalpha=-1.634010,
        CLq=10.137584,
        Cmq=-24.376066,
        CYbeta=-0.367231,
        Clbeta=-0.080738,
        Cnbeta=0.080613,
        CYp=-0.064992,
        Clp=-0.686618,
        Cnp=-0.039384,
        CYr=0.213412,
        Clr=0.119718,
        Cnr=-0.052324,
        CLde=0.006776,
        Cmde=-0.06,
        CYda=-0.000754,
        Clda=-0.02,
        Cnda=-0.000078,
        CYdr=0.003056,
        Cldr=0.000157,
        Cndr=-0.000856,
    )


# Control derivatives of ttwistor.m as AVL reports them, per DEGREE of
# deflection, before Frew's 5/8/15 adjustments of Cmde and Clda.
_TTWISTOR_AVL_CONTROL_PER_DEG = {
    "CLde": 0.006776,
    "Cmde": -0.028684,
    "CYda": -0.000754,
    "Clda": -0.006290,
    "Cnda": -0.000078,
    "CYdr": 0.003056,
    "Cldr": 0.000157,
    "Cndr": -0.000856,
}


def ttwistor_corr() -> AircraftParameters:
    """ttwistor() with its control derivatives converted to per radian.

    AVL gives control derivatives per degree of deflection, and ttwistor.m
    (and so ttwistor()) uses them unchanged with deflections in radians,
    which leaves every control surface about 57x too weak: full aileron
    rolls the aircraft at ~11 deg/s, and the straight-and-level trim
    elevator only stays inside +-20 deg between about 19.5 and 22.5 m/s.
    The stability and rate derivatives are per radian already and are kept.

    Here the eight control derivatives are the AVL values times 180/pi.
    Frew's hand adjustments of Cmde and Clda (x2.1 and x3.2 "to give better
    performance") are dropped: they compensated for the same weakness, and
    scaling them as well would overshoot (~650 deg/s full-aileron roll
    rate). Result: ~205 deg/s full-aileron steady roll rate at 20 m/s, and
    a trim elevator of a few degrees across 16-26 m/s.
    """
    deg = 180.0 / np.pi
    return ttwistor().with_overrides(
        name="ttwistor_corr", **{k: v * deg for k, v in _TTWISTOR_AVL_CONTROL_PER_DEG.items()}
    )
