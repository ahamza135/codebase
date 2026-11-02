"""New analytical fold family. Historical analytical functions are not redirected.

Azimuth is clockwise from +Y. The signed normal is (cos(theta), -sin(theta)).
The fold is a height field; a regional plane gives straight, possibly plunging
cylinder generators. NumPy is loaded only when evaluating coordinates.
"""

from dataclasses import dataclass
import math

from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS, REGISTRY
from thesis_AHS.parameter_transforms import finite_number


FAMILY = "configurable_sinusoidal_fold"
# Numerical safety guard, not an approved physical wavelength bound.
MAX_PHASE_MAGNITUDE = 1e6


def validate_domain(domain):
    if not isinstance(domain, (list, tuple)) or len(domain) != 6:
        raise ValueError("Geometry domain must be [xmin,xmax,ymin,ymax,zmin,zmax].")
    for bound in domain:
        finite_number(bound, "geometry domain bound")
    for low, high in zip(domain[::2], domain[1::2]):
        if not low < high or not math.isfinite(high-low):
            raise ValueError("Geometry domain widths must be positive and finite.")


def _periodic_present(low, high, offset):
    return math.ceil((low-offset)/(2*math.pi)) <= math.floor((high-offset)/(2*math.pi))


@dataclass(frozen=True)
class ConfigurableFold:
    wavelength: float
    fold_steepness: float
    fold_axis_azimuth: float
    tilt_x: float
    tilt_y: float
    stack_thickness: float
    base_elevation: float
    origin: tuple
    domain: tuple

    def __post_init__(self):
        for name in GEOMETRY_PARAMETERS:
            REGISTRY[name].validate(getattr(self, name))
        finite_number(self.base_elevation, "base_elevation")
        if not isinstance(self.origin, (list, tuple)) or len(self.origin) != 2:
            raise ValueError("origin must contain fixed X and Y coordinates.")
        for value in self.origin:
            finite_number(value, "origin coordinate")
        validate_domain(self.domain)
        object.__setattr__(self, "origin", tuple(self.origin))
        object.__setattr__(self, "domain", tuple(self.domain))
        if not math.isfinite(self.amplitude) or not math.isfinite(self.wave_number):
            raise ValueError("Derived amplitude/wave number is numerically invalid.")
        phases = [self.wave_number*self._normal_coordinate(x, y) for x, y in self._corners()]
        if not all(math.isfinite(p) and abs(p) <= MAX_PHASE_MAGNITUDE for p in phases):
            raise ValueError("Domain phase exceeds the numerical phase safety limit.")
        self.validate_full_domain()

    @property
    def amplitude(self):
        return self.fold_steepness * (self.wavelength/(2*math.pi))

    @property
    def wave_number(self):
        return 2*math.pi/self.wavelength

    @property
    def axis(self):
        if self.fold_axis_azimuth == 0:
            return (0., 1.)
        if self.fold_axis_azimuth == 90:
            return (1., 0.)
        theta = math.radians(self.fold_axis_azimuth)
        return (math.sin(theta), math.cos(theta))

    @property
    def normal(self):
        ax, ay = self.axis
        return (ay, -ax)

    @property
    def input_values(self):
        return {name: getattr(self, name) for name in GEOMETRY_PARAMETERS}

    @property
    def physical_values(self):
        return {
            **self.input_values, "amplitude": self.amplitude,
            "global_max_fold_slope": self.fold_steepness,
            "axis_inclination_degrees": math.degrees(math.atan(self.tilt_x*self.axis[0] + self.tilt_y*self.axis[1])),
        }

    def _corners(self):
        xmin, xmax, ymin, ymax = self.domain[:4]
        return ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))

    def _normal_coordinate(self, x, y):
        return self.normal[0]*(x-self.origin[0]) + self.normal[1]*(y-self.origin[1])

    def _height(self, x, y):
        return (self.base_elevation + self.amplitude*math.sin(self.wave_number*self._normal_coordinate(x, y))
                + self.tilt_x*(x-self.origin[0]) + self.tilt_y*(y-self.origin[1]))

    def _edge_values(self, start, end):
        x, y = start
        dx, dy = end[0]-x, end[1]-y
        du = self.normal[0]*dx + self.normal[1]*dy
        dp = self.tilt_x*dx + self.tilt_y*dy
        values = [self._height(*start), self._height(*end)]
        oscillatory_derivative = self.fold_steepness*du
        if oscillatory_derivative == 0:
            return values
        ratio = -dp/oscillatory_derivative
        if not -1 <= ratio <= 1:
            return values
        phase0 = self.wave_number*self._normal_coordinate(x, y)
        phase_delta = self.wave_number*du
        low, high = sorted((phase0, phase0+phase_delta))
        angle = math.acos(ratio)
        for offset in (angle, -angle):
            first = math.ceil((low-offset)/(2*math.pi))
            last = math.floor((high-offset)/(2*math.pi))
            if first > last:
                continue
            # Same branch has constant sine; the plane changes linearly with
            # cycle number. Only the first and last stationary points are needed.
            for cycle in {first, last}:
                t = (offset+2*math.pi*cycle-phase0)/phase_delta
                if 0 <= t <= 1:
                    values.append(self._height(x+t*dx, y+t*dy))
        return values

    def domain_diagnostics(self):
        corners = self._corners()
        candidates = []
        for i in range(4):
            candidates.extend(self._edge_values(corners[i], corners[(i+1)%4]))
        lower_min, lower_max = min(candidates), max(candidates)
        phases = [self.wave_number*self._normal_coordinate(x, y) for x, y in corners]
        phase_min, phase_max = min(phases), max(phases)
        cosines = [math.cos(phase_min), math.cos(phase_max)]
        if _periodic_present(phase_min, phase_max, 0):
            cosines.append(1.)
        if _periodic_present(phase_min, phase_max, math.pi):
            cosines.append(-1.)
        max_slope = max(math.hypot(
            self.tilt_x+self.fold_steepness*c*self.normal[0],
            self.tilt_y+self.fold_steepness*c*self.normal[1],
        ) for c in (min(cosines), max(cosines)))
        upper_min, upper_max = lower_min+self.stack_thickness, lower_max+self.stack_thickness
        values = (lower_min, lower_max, upper_min, upper_max, max_slope)
        finite = all(math.isfinite(value) for value in values)
        separation_resolved = upper_min > lower_min and upper_max > lower_max
        return {
            "lower_min": lower_min, "lower_max": lower_max,
            "upper_min": upper_min, "upper_max": upper_max,
            "minimum_separation": self.stack_thickness,
            "maximum_total_slope": max_slope,
            "minimum_upward_normal_z": 1/math.hypot(1., max_slope),
            "interfaces_ordered": separation_resolved,
            "non_overturned": finite and 1/math.hypot(1., max_slope) > 0,
            "domain_valid": finite and separation_resolved and lower_min >= self.domain[4] and upper_max <= self.domain[5],
            "extrema_method": "analytic_rectangle_edges_and_stationary_points",
        }

    def validate_full_domain(self):
        diagnostics = self.domain_diagnostics()
        if not diagnostics["domain_valid"] or diagnostics["minimum_upward_normal_z"] <= 0:
            raise ValueError(f"Invalid full-domain height-field geometry: {diagnostics}")
        return diagnostics

    def _coordinates(self, x, y):
        import numpy as np
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        xmin, xmax, ymin, ymax = self.domain[:4]
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))
                and np.all((xmin <= x) & (x <= xmax)) and np.all((ymin <= y) & (y <= ymax))):
            raise ValueError("Evaluation XY must be finite and inside the declared domain.")
        return x, y

    def folded_component(self, x, y):
        import numpy as np
        x, y = self._coordinates(x, y)
        return self.amplitude*np.sin(self.wave_number*self._normal_coordinate(x, y))

    def interfaces(self, x, y):
        x, y = self._coordinates(x, y)
        lower = (self.base_elevation + self.folded_component(x, y)
                 + self.tilt_x*(x-self.origin[0]) + self.tilt_y*(y-self.origin[1]))
        return lower, lower+self.stack_thickness

    def gradient(self, x, y):
        import numpy as np
        x, y = self._coordinates(x, y)
        slope = self.fold_steepness*np.cos(self.wave_number*self._normal_coordinate(x, y))
        return self.tilt_x+slope*self.normal[0], self.tilt_y+slope*self.normal[1]
