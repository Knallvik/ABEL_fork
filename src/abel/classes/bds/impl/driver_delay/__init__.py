# This file is part of ABEL
# Copyright 2025, The ABEL Authors
# Authors: C.A.Lindstrøm(1), J.B.B.Chen(1), O.G.Finnerud(1), D.Kalvik(1), E.Hørlyk(1), A.Huebl(2), K.N.Sjobak(1), E.Adli(1)
# Affiliations: 1) University of Oslo, 2) LBNL
# License: GPL-3.0-or-later
#
# Default lattice parameters based on:
# D. Kalvik et al., "Driver-delay chicanes for a multistage plasma-based accelerator facility",
# J. Phys.: Conf. Ser. 3266 (2026) 012007, doi:10.1088/1742-6596/3266/1/012007.

from dataclasses import dataclass, field
import copy
import json
import numpy as np
import scipy.constants as SI
from scipy.optimize import minimize, least_squares, root_scalar

from abel.classes.bds.bds import BeamDeliverySystem
from abel.utilities.relativity import energy2momentum


@dataclass
class LatticeElement:
    """
    Pure-Python, pickleable representation of a magnetic beamline element.

    All quantities are in SI units:
    - ``ds`` : element length [m]
    - ``phi`` : sector dipole bending angle [rad]
    - ``B`` : dipole magnetic field [T]
    - ``k`` : quadrupole focusing strength [m^-2]
    - ``k_normal``, ``k_skew`` : multipole strengths [m^-(n+1)]
    """
    kind: str
    ds: float
    name: str = ''
    phi: float = 0.0
    B: float = 0.0
    k: float = 0.0
    k_normal: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    k_skew: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    nslice: int = 100

    def __post_init__(self):
        self.ds = float(self.ds)
        self.phi = float(self.phi)
        self.B = float(self.B)
        self.k = float(self.k)
        self.k_normal = [float(v) for v in self.k_normal]
        self.k_skew = [float(v) for v in self.k_skew]
        self.nslice = int(self.nslice)
        if not self.name:
            self.name = self.kind


def to_lattice_element(element):
    """
    Convert an ImpactX element (or existing :class:`LatticeElement`) into a
    pickleable :class:`LatticeElement`.
    """
    if isinstance(element, LatticeElement):
        return element

    cls_name = type(element).__name__
    elem_name = getattr(element, 'name', '')
    ds = float(getattr(element, 'ds', 0.0))
    nslice = int(getattr(element, 'nslice', 100))

    if cls_name in ('ExactSbend', 'Sbend') or elem_name == 'dipole' or hasattr(element, 'phi'):
        return LatticeElement(
            kind='dipole',
            name=elem_name or 'dipole',
            ds=ds,
            phi=float(getattr(element, 'phi', 0.0)),
            B=float(getattr(element, 'B', 0.0)),
            nslice=nslice,
        )
    if cls_name in ('ExactQuad', 'Quad') or elem_name == 'quad' or hasattr(element, 'k'):
        return LatticeElement(
            kind='quad',
            name=elem_name or 'quad',
            ds=ds,
            k=float(getattr(element, 'k', 0.0)),
            nslice=nslice,
        )
    if cls_name in ('ExactMultipole', 'Multipole') or elem_name == 'sextupole':
        if hasattr(element, 'to_dict'):
            d = element.to_dict()
            k_normal = list(d.get('k_normal', [0.0, 0.0, 0.0]))
            k_skew = list(d.get('k_skew', [0.0, 0.0, 0.0]))
        else:
            k_normal = list(getattr(element, 'k_normal', [0.0, 0.0, 0.0]))
            k_skew = list(getattr(element, 'k_skew', [0.0, 0.0, 0.0]))
        return LatticeElement(
            kind='sextupole',
            name=elem_name or 'sextupole',
            ds=ds,
            k_normal=k_normal,
            k_skew=k_skew,
            nslice=nslice,
        )
    if cls_name in ('ExactDrift', 'Drift') or elem_name == 'drift':
        return LatticeElement(
            kind='drift',
            name=elem_name or 'drift',
            ds=ds,
            nslice=nslice,
        )

    raise TypeError(f"Unsupported lattice element type: {type(element)}")


class DriverDelaySystem(BeamDeliverySystem):
    """
    Pure-Python / NumPy driver delay-chicane beam delivery system.

    By default, constructs a symmetric 8-dipole, 9-quadrupole undulating delay
    chicane (~1 ns delay in 12.4 m at 2.5 GeV with periodic first-order Twiss,
    horizontal dispersion, and longitudinal dispersion). All lattice geometry,
    magnetic field, and initial Twiss parameters are stored as attributes so
    users can modify them and rebuild via :meth:`build_delay_chicane_lattice`,
    or pass a custom ``lattice``.

    Handles lattice construction, orbit/delay geometry, linear and second-order
    optics matching, length/energy scaling, and JSON optics persistence without
    storing unpickleable backend objects. Subclasses such as
    :class:`DriverDelaySystemImpactX` implement particle tracking.

    All units follow ABEL SI conventions with energy in eV:
    - ``E_nom`` : nominal beam energy [eV]
    - ``delay_per_stage`` : target time delay per stage [s]
    - lengths / betas / dispersion / R56 : [m]
    - magnetic fields : [T]
    - quadrupole strengths ``k`` : [m^-2]
    - sextupole strengths ``m`` : [m^-3]
    """

    def __init__(
        self,
        E_nom=2.5e9,
        delay_per_stage=1e-9,
        length_stage=12.4,
        num_stages=2,
        ks=None,
        B_dipole=1.5,
        l_dipole=1.1,
        l_quads=0.2,
        l_kick=0.9,
        element_gap=0.075,
        dipole_asymmetry=0.0,
        l_diag=2.0,
        l_gap=1.0,
        l_sext=0.1,
        add_sextupoles=False,
        full_cell=True,
        lattice=None,
        ns=100,
        beta0_x=7.032844236507378,
        beta0_y=1.5954354714186898,
        alpha0_x=0.0,
        alpha0_y=0.0,
        Dx0=0.0,
        Dpx0=0.0,
        R560=0.0,
        k_bound=17.0,
    ):
        super().__init__()
        self._E_nom = float(E_nom)
        self._delay_per_stage = float(delay_per_stage)  # [s]
        self.num_stages = num_stages
        self._length_stage = float(length_stage)  # [m]
        self.ks = (
            [
                5.127577936951166,
                -3.0017896245910607,
                5.323332748721178,
                -4.551970476424998,
                14.225439732982728,
            ]
            if ks is None
            else list(ks)
        )
        self.ns = int(ns)
        self.beta0_x = float(beta0_x)
        self.beta0_y = float(beta0_y)
        self.alpha0_x = float(alpha0_x)
        self.alpha0_y = float(alpha0_y)
        self.Dx0 = float(Dx0)
        self.Dpx0 = float(Dpx0)
        self.R560 = float(R560)
        self.k_bound = k_bound

        # Lattice-element geometry & magnetic attributes [m, T]
        self.l_quads = float(l_quads)
        self.l_kick = float(l_kick)
        self.element_gap = float(element_gap)
        self.l_dipole = float(l_dipole)
        self.dipole_asymmetry = float(dipole_asymmetry)
        self.l_gap = float(l_gap)
        self.l_diag = float(l_diag)
        self.l_sext = float(l_sext)
        self.add_sextupoles = bool(add_sextupoles)
        self.full_cell = bool(full_cell)

        self.B_dipole = float(B_dipole)
        self.full_extend = 0

        self._lattice = []
        self._lattice_backup = None
        self.indices_quads = []
        self.indices_dipoles = []
        self.indices_sextupoles = []

        if lattice is not None:
            self.lattice = lattice
            if len(self._lattice) > 0:
                self.update_lattice()
                self.backup_lattice()
        else:
            self.build_delay_chicane_lattice(full_cell=self.full_cell)

    # --------------------------------------------------
    # Properties
    # --------------------------------------------------
    @property
    def E_nom(self):
        """Nominal beam energy [eV]."""
        return self._E_nom

    @E_nom.setter
    def E_nom(self, value):
        self._E_nom = float(value)

    @property
    def delay_per_stage(self):
        """Target time delay per stage [s]."""
        return self._delay_per_stage

    @delay_per_stage.setter
    def delay_per_stage(self, value):
        self._delay_per_stage = float(value)

    @property
    def length_stage(self):
        """Nominal stage length [m]."""
        return self._length_stage

    @length_stage.setter
    def length_stage(self, value):
        self._length_stage = float(value)

    @property
    def l_initial_drift(self):
        """Initial drift length to quadrupole 1, ``l_kick / 2`` [m]."""
        return self.l_kick / 2.0

    @l_initial_drift.setter
    def l_initial_drift(self, value):
        self.l_kick = 2.0 * float(value)

    @property
    def lattice(self):
        """List of :class:`LatticeElement` defining the delay beamline."""
        return self._lattice

    @lattice.setter
    def lattice(self, elements):
        self._lattice = [to_lattice_element(el) for el in elements]

    # --------------------------------------------------
    # Physics / rigidity helpers
    # --------------------------------------------------
    def get_magnetic_rigidity(self):
        """Return exact relativistic magnetic rigidity B*rho = p/e [T*m]."""
        return energy2momentum(self.E_nom) / SI.e

    def get_length(self):
        """Total path length along the reference orbit [m]."""
        return float(sum(element.ds for element in self._lattice))

    def get_nom_energy(self):
        """Return nominal beam energy [eV]."""
        return self._E_nom

    def get_dipole_lengths(self):
        """Estimate default dipole length [m] from stage length and delay."""
        return (
            self.length_stage
            + SI.c * self.delay_per_stage
            - self.l_gap / 2.0
            - self.l_kick / 2.0
            - self.l_diag
        ) / 4.0

    # --------------------------------------------------
    # Element & lattice builders
    # --------------------------------------------------
    def add_drift(self, ds, nslice=None, name='drift'):
        elem = LatticeElement(kind='drift', name=name, ds=ds, nslice=self.ns if nslice is None else nslice)
        self._lattice.append(elem)
        return elem

    def add_dipole(self, ds, B=None, phi=None, nslice=None, name='dipole'):
        B_rho = self.get_magnetic_rigidity()
        if B is None and phi is None:
            B = self.B_dipole
            phi = ds * B / B_rho
        elif phi is None:
            phi = ds * B / B_rho
        elif B is None:
            B = phi * B_rho / ds
        elem = LatticeElement(
            kind='dipole',
            name=name,
            ds=ds,
            phi=phi,
            B=B,
            nslice=self.ns if nslice is None else nslice,
        )
        self._lattice.append(elem)
        return elem

    def add_quad(self, ds, k=0.0, nslice=None, name='quad'):
        elem = LatticeElement(kind='quad', name=name, ds=ds, k=k, nslice=self.ns if nslice is None else nslice)
        self._lattice.append(elem)
        return elem

    def add_sextupole(self, ds=None, m=0.0, nslice=None, name='sextupole'):
        ds_val = self.l_sext if ds is None else ds
        elem = LatticeElement(
            kind='sextupole',
            name=name,
            ds=ds_val,
            k_normal=[0.0, 0.0, float(m)],
            k_skew=[0.0, 0.0, 0.0],
            nslice=self.ns if nslice is None else nslice,
        )
        self._lattice.append(elem)
        return elem

    def build_delay_chicane_lattice(
        self,
        B=None,
        l_dipole=None,
        l_quad=None,
        element_gap=None,
        l_kick=None,
        dipole_asymmetry=None,
        ks=None,
        add_sextupoles=None,
        l_sext=None,
        full_cell=None,
    ):
        """
        Build the symmetric undulating driver delay-chicane lattice from the
        instance attributes, update element indices, and save a backup copy.

        The half-cell consists of an initial drift ``l_kick / 2`` followed by
        alternating quadrupoles and 4 dipoles (``+B, +B, -B, -B``) separated by
        ``element_gap``, ending in a half-quadrupole ``Q5`` at the symmetry
        plane. When ``full_cell=True`` (the default), the half-cell is mirrored
        via :meth:`extend_lattice` so ``Q5`` merges into a full quadrupole of
        length ``l_quads``, yielding the periodic 8-dipole, 9-quadrupole
        chicane with ``x_end = 0`` and ``theta_end = 0``.

        Any keyword argument that is provided also updates the corresponding
        attribute on ``self``.

        Parameters
        ----------
        B : [T] float, optional
            Dipole magnetic field magnitude. Defaults to ``self.B_dipole``.
        l_dipole : [m] float, optional
            Average dipole length. Defaults to ``self.l_dipole``.
        l_quad : [m] float, optional
            Quadrupole length. Defaults to ``self.l_quads``.
        element_gap : [m] float, optional
            Drift spacing between adjacent magnets. Defaults to ``self.element_gap``.
        l_kick : [m] float, optional
            Full kicker drift between consecutive chicanes (entry/exit drifts
            are ``l_kick / 2``). Defaults to ``self.l_kick``.
        dipole_asymmetry : [m] float, optional
            Length shift between outer and inner dipoles (``L1 = L - a``,
            ``L2 = L + a``). Defaults to ``self.dipole_asymmetry``.
        ks : sequence of float, optional
            Quadrupole strengths [m^-2]: 5 values ``[k1..k5]`` for a symmetric
            chicane, or 9 values for an asymmetric full cell. Defaults to
            ``self.ks``.
        add_sextupoles : bool, optional
            If True, inserts sextupole slots adjacent to dispersive quads.
            Defaults to ``self.add_sextupoles``.
        l_sext : [m] float, optional
            Sextupole length when ``add_sextupoles=True``. Defaults to ``self.l_sext``.
        full_cell : bool, optional
            If True, mirrors the half-cell into the full 8-dipole, 9-quadrupole
            periodic chicane. If False, leaves the 4-dipole, 5-quadrupole
            half-cell for symmetric matching. Defaults to ``self.full_cell``.
        """
        if B is not None:
            self.B_dipole = float(B)
        if l_dipole is not None:
            self.l_dipole = float(l_dipole)
        if l_quad is not None:
            self.l_quads = float(l_quad)
        if element_gap is not None:
            self.element_gap = float(element_gap)
        if l_kick is not None:
            self.l_kick = float(l_kick)
        if dipole_asymmetry is not None:
            self.dipole_asymmetry = float(dipole_asymmetry)
        if ks is not None:
            self.ks = [float(v) for v in ks]
        if add_sextupoles is not None:
            self.add_sextupoles = bool(add_sextupoles)
        if l_sext is not None:
            self.l_sext = float(l_sext)
        if full_cell is not None:
            self.full_cell = bool(full_cell)

        B_val = self.B_dipole
        L = self.l_dipole
        lq = self.l_quads
        gap = self.element_gap
        ls = self.l_sext
        use_sext = self.add_sextupoles

        k_half = (
            list(self.ks[:5])
            if len(self.ks) >= 5
            else [
                5.127577936951166,
                -3.0017896245910607,
                5.323332748721178,
                -4.551970476424998,
                14.225439732982728,
            ]
        )

        L1 = L - self.dipole_asymmetry
        L2 = L + self.dipole_asymmetry

        self._lattice = []
        self.full_extend = 0

        # Entry straight (L_d,0 = l_kick / 2) + quad 1
        self.add_drift(self.l_kick / 2.0)
        self.add_quad(lq, k=k_half[0])
        self.add_drift(gap)

        # 1st dipole (+B)
        self.add_dipole(L1, B=B_val)

        # Quad 2 between 1st and 2nd dipoles
        self.add_drift(gap)
        if use_sext:
            self.add_sextupole(ls, m=0.0)
            self.add_drift(gap)
        self.add_quad(lq, k=k_half[1])
        self.add_drift(gap)

        # 2nd dipole (+B)
        self.add_dipole(L2, B=B_val)

        # Quad 3 between 2nd and 3rd dipoles
        self.add_drift(gap)
        self.add_quad(lq, k=k_half[2])
        self.add_drift(gap)

        # 3rd dipole (-B)
        self.add_dipole(L2, B=-B_val)

        # Quad 4 between 3rd and 4th dipoles
        self.add_drift(gap)
        if use_sext:
            self.add_sextupole(ls, m=0.0)
            self.add_drift(gap)
        self.add_quad(lq, k=k_half[3])
        self.add_drift(gap)

        # 4th dipole (-B)
        self.add_dipole(L1, B=-B_val)

        # Half-quad 5 at the half-cell symmetry plane
        self.add_drift(gap)
        self.add_quad(lq / 2.0, k=k_half[4], nslice=max(1, self.ns // 2))

        self.update_lattice()
        if self.full_cell:
            self.extend_lattice()
            if len(self.ks) == len(self.indices_quads):
                self.set_ks(self.ks)
        self.backup_lattice()
        return self._lattice

    # --------------------------------------------------
    # Lattice maintenance & inspection
    # --------------------------------------------------
    def update_lattice(self):
        """
        Normalize any raw ImpactX elements to :class:`LatticeElement`, merge
        adjacent identical quadrupoles (same ``k``), and refresh element index
        lists.
        """
        self._lattice = [to_lattice_element(el) for el in self._lattice]

        i = 1
        while i < len(self._lattice):
            current = self._lattice[i]
            prev = self._lattice[i - 1]
            if (
                current.name == 'quad'
                and prev.name == 'quad'
                and np.isclose(prev.k, current.k, rtol=1e-9, atol=1e-12)
            ):
                prev.ds += current.ds
                self._lattice.pop(i)
            else:
                i += 1

        self.indices_quads = [i for i, el in enumerate(self._lattice) if el.name == 'quad']
        self.indices_dipoles = [i for i, el in enumerate(self._lattice) if el.name == 'dipole']
        self.indices_sextupoles = [i for i, el in enumerate(self._lattice) if el.name == 'sextupole']

    def backup_lattice(self):
        """Store a deep copy of the current lattice and optics settings."""
        self.update_lattice()
        self._lattice_backup = self.copy_lattice()
        self.ks = [self._lattice[i].k for i in self.indices_quads]

    def reset_lattice(self):
        """Restore the lattice from the most recent :meth:`backup_lattice`."""
        if self._lattice_backup is None:
            print('No lattice backup stored yet. Call backup_lattice() first.')
            return
        self._lattice = copy.deepcopy(self._lattice_backup)
        self.update_lattice()
        if len(self.ks) == len(self.indices_quads):
            self.set_ks(self.ks)

    def copy_lattice(self):
        """Return a deep copy of the pure-Python lattice."""
        self._lattice = [to_lattice_element(el) for el in self._lattice]
        return copy.deepcopy(self._lattice)

    def extend_lattice(self, full=False, quad_last=False):
        """
        Extend the lattice by mirroring or inverting a copy of the current cell.
        """
        self.update_lattice()
        deep_copy = self.copy_lattice()
        if quad_last:
            deep_copy = deep_copy[:-1]

        if full and self.full_extend < 1:
            for element in deep_copy:
                if element.name == 'dipole':
                    element.phi = -element.phi
                    element.B = -element.B
            self.full_extend += 1
        else:
            deep_copy.reverse()

        self._lattice.extend(deep_copy)
        self.update_lattice()

    def scale_lattice(self, scale=1.0):
        """Uniformly scale all element lengths by ``scale``."""
        for element in self._lattice:
            element.ds *= scale

    def get_quad_count(self):
        """Return the number of distinct quadrupoles in the lattice."""
        return sum(1 for el in self._lattice if el.name == 'quad') - self.get_n_double_quads()

    def get_quad_counts(self):
        """Alias for :meth:`get_quad_count`."""
        return self.get_quad_count()

    def get_n_double_quads(self):
        """Count adjacent quadrupole pairs in the lattice."""
        return sum(1 for i in self.indices_quads if (i + 1) in self.indices_quads)

    def get_n_dobble_quads(self):
        """Deprecated alias for :meth:`get_n_double_quads`."""
        return self.get_n_double_quads()

    def set_B_field(self, B):
        """
        Set dipole magnetic field magnitude ``B`` [T] across all dipoles,
        updating both ``element.B`` and ``element.phi`` consistently using
        exact relativistic rigidity.
        """
        B_rho = self.get_magnetic_rigidity()
        self.B_dipole = float(B)
        for element in self._lattice:
            if element.name == 'dipole':
                sign = np.sign(element.phi) if element.phi != 0.0 else (np.sign(element.B) if element.B != 0.0 else 1.0)
                element.B = float(B) * sign
                element.phi = element.ds * element.B / B_rho

    def set_ks(self, ks, lattice=None, ks_to_set='all'):
        """Assign quadrupole focusing strengths ``ks`` [m^-2]."""
        target = self._lattice if lattice is None else lattice
        indices = self.indices_quads if lattice is None else [i for i, el in enumerate(target) if el.name == 'quad']
        if ks_to_set == 'all':
            for i, j in enumerate(indices):
                target[j].k = float(ks[i])
        else:
            k_idx = 0
            for i, j in enumerate(indices):
                if i in ks_to_set:
                    target[j].k = float(ks[k_idx])
                    k_idx += 1

    def set_ms(self, ms, ms_to_set='all'):
        """Assign sextupole strengths ``ms`` [m^-3] in place."""
        if ms_to_set == 'all':
            for i, j in enumerate(self.indices_sextupoles):
                self._lattice[j].k_normal = [0.0, 0.0, float(ms[i])]
                self._lattice[j].k_skew = [0.0, 0.0, 0.0]
        else:
            m_idx = 0
            for i, j in enumerate(self.indices_sextupoles):
                if i in ms_to_set:
                    self._lattice[j].k_normal = [0.0, 0.0, float(ms[m_idx])]
                    self._lattice[j].k_skew = [0.0, 0.0, 0.0]
                    m_idx += 1

    def save_optics(self, filepath):
        """
        Save matched quadrupole strengths and initial beta functions to JSON
        in the format ``[k_0, ..., k_N, beta0_x, beta0_y]``.
        """
        self.update_lattice()
        ks = [float(self._lattice[i].k) for i in self.indices_quads]
        payload = ks + [float(self.beta0_x), float(self.beta0_y)]
        with open(filepath, 'w') as fout:
            json.dump(payload, fout, indent=2)

    def load_optics(self, filepath, mirror_if_half=True):
        """
        Load quadrupole strengths and ``(beta0_x, beta0_y)`` from JSON.
        If the file holds a half-cell and the current lattice is extended,
        automatically mirrors the quadrupole list when ``mirror_if_half=True``.
        """
        self.update_lattice()
        with open(filepath, 'r') as fin:
            data = json.load(fin)
        ks = list(data[:-2])
        self.beta0_x, self.beta0_y = float(data[-2]), float(data[-1])

        n_quads = len(self.indices_quads)
        if mirror_if_half and len(ks) != n_quads:
            if 2 * len(ks) - 1 == n_quads:
                ks = ks + ks[-2::-1]
            elif 2 * len(ks) == n_quads:
                ks = ks + ks[::-1]
        self.set_ks(ks)
        return np.array(ks), np.array([self.beta0_x, self.beta0_y])

    def get_elements_arrays_from_lattice(self, lengths: bool = True, dipoles: tuple = (False, 'inv_rhos'), quads: bool = False, sext: bool = False):
        """
        Extract NumPy arrays of element parameters for ``beam_physics`` routines.
        """
        if lengths:
            yield np.array([el.ds for el in self._lattice], dtype=float)

        if dipoles[0]:
            if dipoles[1] == 'inv_rhos':
                yield np.array(
                    [el.phi / el.ds if el.kind == 'dipole' and el.ds != 0.0 else 0.0 for el in self._lattice],
                    dtype=float,
                )
            elif dipoles[1] == 'phis':
                yield np.array(
                    [el.phi if el.kind == 'dipole' else 0.0 for el in self._lattice],
                    dtype=float,
                )
            else:
                raise ValueError("dipoles[1] must be 'inv_rhos' or 'phis'.")

        if quads:
            yield np.array(
                [el.k if el.name == 'quad' else 0.0 for el in self._lattice],
                dtype=float,
            )

        if sext:
            yield np.array(
                [el.k_normal[2] if el.name == 'sextupole' and len(el.k_normal) > 2 else 0.0 for el in self._lattice],
                dtype=float,
            )

    # --------------------------------------------------
    # Orbit, delay, and geometric constraints (all SI)
    # --------------------------------------------------
    def get_orbit(self, B_multiplier=1.0):
        """Compute reference orbit ``(theta_final, evolution)`` via ``evolve_orbit``."""
        from abel.utilities.beam_physics import evolve_orbit
        ls, inv_rs = self.get_elements_arrays_from_lattice(dipoles=(True, 'inv_rhos'))
        inv_rs = inv_rs * B_multiplier
        return evolve_orbit(ls=ls, inv_rhos=inv_rs, plot=False)

    def get_projected_length(self, B_multiplier=1.0):
        """Return longitudinal projection of the reference orbit [m]."""
        _, evolution = self.get_orbit(B_multiplier=B_multiplier)
        return float(evolution[0, -1])

    def get_delay(self, B_multiplier=1.0):
        """Return path-length time delay relative to straight line [s]."""
        ls, = self.get_elements_arrays_from_lattice(lengths=True)
        _, evolution = self.get_orbit(B_multiplier=B_multiplier)
        return float((np.sum(ls) - evolution[0, -1]) / SI.c)

    def get_z_elements(self, theta0=0.0):
        ls, phis, ks = self.get_elements_arrays_from_lattice(dipoles=(True, 'phis'), quads=True)

        dipoles = []
        quads = []
        sexts = []
        L_z0 = 0.0

        for i, (l, phi, k) in enumerate(zip(ls, phis, ks)):
            if i in self.indices_sextupoles:
                L_z = l * np.cos(theta0)
                sexts.append(L_z0 + L_z / 2.0)

            if phi != 0.0:
                r = l / phi
                L_z = 2.0 * abs(r) * np.sin(abs(phi) / 2.0) * np.cos(theta0 + phi / 2.0)
                dipoles.append((L_z0 + L_z / 2.0, -1 if phi < 0.0 else 1))
                theta0 += phi
                L_z0 += L_z
            elif k != 0.0:
                L_z = l * np.cos(theta0)
                quads.append((L_z0 + L_z / 2.0, -1 if k < 0.0 else 1))
                L_z0 += L_z
            else:
                L_z0 += l * np.cos(theta0)

        return {'dipoles': dipoles, 'quads': quads, 'sextupoles': sexts}

    def constraint(self, B_multiplier=1.0, plot=True, rotate=False, save=None, fig_size=None):
        """
        Evaluate orbit geometry constraints ``(projected_length - length_stage, hypotenuse)``
        and optionally plot the reference orbit and magnet schematic.
        """
        ls, = self.get_elements_arrays_from_lattice(lengths=True)
        theta, evolution = self.get_orbit(B_multiplier=B_multiplier)

        hypotenuse = float(np.sqrt(evolution[0, -1]**2 + evolution[1, -1]**2))
        delay_s = float((np.sum(ls) - evolution[0, -1]) / SI.c)

        if not plot and save is None:
            return float(evolution[0, -1] - self.length_stage), hypotenuse

        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.lines import Line2D

        phi = np.arctan(evolution[1, -1] / evolution[0, -1]) if rotate else 0.0
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])

        elements_location = self.get_z_elements(theta0=-phi)
        dipoles = elements_location['dipoles']
        quads = elements_location['quads']
        sexts = elements_location['sextupoles']

        rotated_data = np.dot(np.array([evolution[0, :], evolution[1, :]]).T, R)
        rotated_x = rotated_data[:, 0]
        rotated_y = rotated_data[:, 1]

        if fig_size is not None:
            fig, ax = plt.subplots(2, 1, figsize=fig_size, gridspec_kw={'height_ratios': [4, 1]})
        else:
            fig, ax = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]})
            fig.tight_layout()

        ax[0].plot(rotated_x, rotated_y)
        ax[0].grid()
        ax[0].set_xlabel("z (m)")
        ax[0].set_ylabel("x (m)")
        ax[0].set_title("Delay chicane orbit")
        ax[1].tick_params(axis='y', left=False, labelleft=False)
        ax[1].tick_params(axis='x', bottom=False, labelbottom=False)

        dipole_width, dipole_height = 0.5, 0.2
        quad_width, quad_height = 0.1, 0.4

        for z_, pos in dipoles:
            corner_y = 0.0 if pos == 1 else -dipole_height
            ax[1].add_patch(patches.Rectangle((z_ - dipole_width / 2.0, corner_y), dipole_width, dipole_height, facecolor='black', label='Dipole'))

        for z_, pos in quads:
            corner_y = 0.0 if pos == 1 else -quad_height
            ax[1].add_patch(patches.Rectangle((z_ - quad_width / 2.0, corner_y), quad_width, quad_height, facecolor='black', label='Quadrupole'))

        if len(sexts) > 0:
            ax[1].scatter(sexts, [0.0] * len(sexts), marker='d', color='tab:red', s=50, zorder=10, label='Sextupole')

        ax[1].set_ylim(-(quad_height + 0.5 * quad_height), quad_height + 0.5 * quad_height)
        ax[1].set_xlim(ax[0].get_xlim())
        ax[1].axhline(0.0, color='black', linewidth=1.2, zorder=0)
        ax[1].set_aspect('auto', adjustable='box')

        handles, labels = ax[1].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if 'Quadrupole' in by_label:
            by_label['Quadrupole'] = Line2D([], [], color='black', marker='|', linestyle='None', markersize=15, markeredgewidth=3, label='Quadrupole')

        ax[0].legend(by_label.values(), by_label.keys(), loc='upper right', frameon=True, facecolor='white', edgecolor='lightgray')

        if save is not None:
            fig.savefig(save, bbox_inches='tight')
        if plot:
            plt.show()
        else:
            plt.close(fig)

        print(f"phi0 = {phi:.4f} rad, phi_end = {theta:.4f} rad, delay = {delay_s:.4e} s ({delay_s*1e9:.4f} ns)")
        return float(evolution[0, -1] - self.length_stage), hypotenuse

    # --------------------------------------------------
    # Optics matching (least_squares + lazy evaluation)
    # --------------------------------------------------
    def match_lattice(
        self,
        matching_functions,
        ks_matched=False,
        ks_to_match='all',
        method='least_squares',
        inv_rs_to_match=None,
        bounds=None,
        match_betas=False,
        extend_symmetrically=0,
        max_nfev=2000,
    ):
        """
        Optimize quadrupole strengths (and optionally initial ``beta0_x``,
        ``beta0_y``) to satisfy the targets in ``matching_functions``.

        Supported ``matching_functions`` keys:
        - ``'D'`` : final horizontal dispersion [m]
        - ``'Dp'`` : final horizontal dispersion derivative
        - ``'DD'`` : final second-order dispersion [m]
        - ``'DDp'`` : final second-order dispersion derivative
        - ``'R56'`` : final longitudinal dispersion [m]
        - ``'beta_x'``, ``'beta_y'`` : target ratio ``beta_final / beta_0``
        - ``'alpha_x'``, ``'alpha_y'`` : final Twiss alpha
        - ``'max_betas'`` : maximum allowed ``beta / beta_0`` along the lattice
        - ``'min_betas'`` : minimum allowed ``beta`` [m] along the lattice
        - ``'Wx'`` : first-order horizontal chromatic amplitude

        Note: linear CSR approximations are intentionally excluded; evaluate CSR
        directly with :class:`DriverDelaySystemImpactX` (``enable_csr=True``).
        """
        if 'csr' in matching_functions:
            raise ValueError(
                "Linear 'csr' matching has been removed because linear CSR approximations are inaccurate "
                "for strong delay chicanes. Evaluate CSR directly using DriverDelaySystemImpactX(enable_csr=True)."
            )

        from abel.utilities.beam_physics import (
            evolve_beta_function,
            evolve_dispersion,
            evolve_R56,
            evolve_second_order_dispersion,
            evolve_chromatic_amplitude,
        )

        self.update_lattice()
        ls, inv_rs, ks, ms = self.get_elements_arrays_from_lattice(
            dipoles=(True, 'inv_rhos'), quads=True, sext=True
        )
        taus = np.zeros_like(ls)
        keys = set(matching_functions.keys())

        need_beta_x_curve = bool(keys & {'max_betas', 'min_betas'})
        need_beta_x = need_beta_x_curve or bool(keys & {'beta_x', 'alpha_x'})
        need_beta_y_curve = bool(keys & {'max_betas', 'min_betas'})
        need_beta_y = need_beta_y_curve or bool(keys & {'beta_y', 'alpha_y'})
        need_R56 = 'R56' in keys
        need_disp = need_R56 or bool(keys & {'D', 'Dp'})
        need_DD = bool(keys & {'DD', 'DDp'})
        need_Wx = 'Wx' in keys

        eval_counter = 0

        def _extend_arrays(ls_a, ks_a, inv_rs_a, ms_a, taus_a):
            ls_, ks_, inv_rs_, ms_, taus_ = ls_a, ks_a, inv_rs_a, ms_a, taus_a
            for i in range(int(extend_symmetrically)):
                if i % 2 == 0:
                    ls_ = np.append(ls_, ls_a[::-1])
                    ks_ = np.append(ks_, ks_a[::-1])
                    inv_rs_ = np.append(inv_rs_, inv_rs_a[::-1])
                    ms_ = np.append(ms_, ms_a[::-1])
                    taus_ = np.append(taus_, taus_a[::-1])
                else:
                    ls_ = np.append(ls_, ls_a)
                    ks_ = np.append(ks_, ks_a)
                    inv_rs_ = np.append(inv_rs_, inv_rs_a)
                    ms_ = np.append(ms_, ms_a)
                    taus_ = np.append(taus_, taus_a)
            return ls_, ks_, inv_rs_, ms_, taus_

        def residuals(params):
            nonlocal eval_counter
            ks_work = ks.copy()

            if ks_to_match == 'all':
                pars = params[:-2] if match_betas else params
                for i, k_val in enumerate(pars):
                    ks_work[self.indices_quads[i]] = k_val
            else:
                idx_p = 0
                for i, j in enumerate(self.indices_quads):
                    if i in ks_to_match:
                        ks_work[j] = params[idx_p]
                        idx_p += 1

            beta_x0 = params[-2] if match_betas else self.beta0_x
            beta_y0 = params[-1] if match_betas else self.beta0_y

            ls_, ks_, inv_rs_, ms_, taus_ = _extend_arrays(ls, ks_work, inv_rs, ms, taus)

            if need_beta_x:
                betax, alphax, evo_x = evolve_beta_function(
                    ls=ls_, ks=ks_, inv_rhos=inv_rs_, beta0=beta_x0, alpha0=self.alpha0_x, fast=not need_beta_x_curve
                )
            if need_beta_y:
                betay, alphay, evo_y = evolve_beta_function(
                    ls=ls_, ks=-ks_, beta0=beta_y0, alpha0=self.alpha0_y, fast=not need_beta_y_curve
                )
            if need_disp:
                D, Dp, evo_D = evolve_dispersion(
                    ls=ls_, ks=ks_, inv_rhos=inv_rs_, Dx0=self.Dx0, Dpx0=self.Dpx0, fast=not need_R56, high_res=need_R56
                )
            if need_R56:
                R56, _ = evolve_R56(
                    ls=ls_, ks=ks_, inv_rhos=inv_rs_, Dx0=self.Dx0, Dpx0=self.Dpx0, R560=self.R560, fast=True, evolution_disp=evo_D
                )
            if need_DD:
                DD, DDp, _ = evolve_second_order_dispersion(
                    ls=ls_, ks=ks_, inv_rhos=inv_rs_, ms=ms_, taus=taus_, fast=True
                )
            if need_Wx:
                Wx, _ = evolve_chromatic_amplitude(
                    ls=ls_, inv_rhos=inv_rs_, ks=ks_, ms=ms_, taus=taus_,
                    beta0=beta_x0, alpha0=self.alpha0_x, Dx0=self.Dx0, Dpx0=self.Dpx0, fast=True,
                )

            res = []
            for key, value in matching_functions.items():
                if key == 'D':
                    res.append(D - value)
                elif key == 'Dp':
                    res.append((Dp - value) * 1e1)
                elif key == 'DD':
                    res.append((DD - value) * 1e1)
                elif key == 'DDp':
                    res.append((DDp - value) * 1e1)
                elif key == 'R56':
                    res.append((R56 - value) * 1e2)
                elif key == 'beta_x':
                    res.append(betax - value * beta_x0)
                elif key == 'beta_y':
                    res.append(betay - value * beta_y0)
                elif key == 'alpha_x':
                    res.append(alphax - value)
                elif key == 'alpha_y':
                    res.append(alphay - value)
                elif key == 'max_betas':
                    res.append(max(float(np.max(evo_x[1, :])) - beta_x0 * value, 0.0))
                    res.append(max(float(np.max(evo_y[1, :])) - beta_y0 * value, 0.0))
                elif key == 'min_betas':
                    res.append(max(value - float(np.min(evo_x[1, :])), 0.0))
                    res.append(max(value - float(np.min(evo_y[1, :])), 0.0))
                elif key == 'Wx':
                    res.append(Wx - value)
                else:
                    raise ValueError(f"Unknown matching_functions key: '{key}'")

            res_arr = np.asarray(res, dtype=float)
            if eval_counter % 10 == 0:
                cost = float(np.sum(res_arr**2))
                print(f'func: {cost:.4e}, eval: {eval_counter}             ', end='\r', flush=True)
            eval_counter += 1
            return res_arr

        # Prepare initial guess
        loop_range = len(self.indices_quads)
        if ks_matched:
            if ks_to_match == 'all':
                x0 = [self._lattice[i].k for i in self.indices_quads]
            else:
                x0 = [self._lattice[j].k for i, j in enumerate(self.indices_quads) if i in ks_to_match]
        else:
            f0 = max((self.get_length() + SI.c * self.delay_per_stage) / 3.0, 1.0)
            k0 = 1.0 / (f0 * self.l_quads)
            x0 = []
            target_indices = range(loop_range) if ks_to_match == 'all' else ks_to_match
            if not bounds:
                for i in target_indices:
                    x0.append(-k0 if i % 2 == 0 else k0)
            else:
                bounds_list = bounds[:-2] if match_betas else bounds
                assert len(bounds_list) == len(list(target_indices))
                for lo, hi in bounds_list:
                    if lo >= 0:
                        x0.append(min(max(k0, lo), hi))
                    elif hi <= 0:
                        x0.append(max(min(-k0, hi), lo))
                    else:
                        x0.append(k0)

        if match_betas:
            x0.extend([self.beta0_x, self.beta0_y])
        x0 = np.asarray(x0, dtype=float)

        if method in ('least_squares', 'trf', 'dogbox'):
            if bounds is not None:
                lb = [b[0] if b[0] is not None else -np.inf for b in bounds]
                ub = [b[1] if b[1] is not None else np.inf for b in bounds]
                ls_bounds = (lb, ub)
            elif self.k_bound is not None:
                n_k = len(x0) - (2 if match_betas else 0)
                lb = [-float(self.k_bound)] * n_k + ([1e-3, 1e-3] if match_betas else [])
                ub = [float(self.k_bound)] * n_k + ([np.inf, np.inf] if match_betas else [])
                ls_bounds = (lb, ub)
            else:
                ls_bounds = (-np.inf, np.inf)

            # Clip x0 safely inside bounds
            x0 = np.clip(x0, np.asarray(ls_bounds[0]) + 1e-12, np.asarray(ls_bounds[1]) - 1e-12)
            n_res = sum(2 if k in ('max_betas', 'min_betas') else 1 for k in matching_functions)
            ls_method = ('dogbox' if n_res < len(x0) else 'trf') if method == 'least_squares' else method
            opt = least_squares(
                fun=residuals,
                x0=x0,
                bounds=ls_bounds,
                method=ls_method,
                x_scale='jac',
                diff_step=1e-6,
                ftol=1e-8,
                xtol=1e-8,
                max_nfev=max_nfev,
            )
        else:
            def scalar_obj(p):
                r = residuals(p)
                return float(np.sum(r**2))
            opt = minimize(
                fun=scalar_obj,
                x0=x0,
                bounds=bounds,
                method=method,
                options={'gtol': 1e-4, 'maxiter': 5000},
            )

        print()
        print("Optimization finished!")
        print(opt)

        if ks_to_match == 'all':
            ks_out = opt.x[:-2] if match_betas else opt.x
        else:
            ks_out = opt.x[:len(ks_to_match)]

        if match_betas:
            return ks_out, opt.x[-2:]
        return ks_out

    def match_second_order_dispersion(
        self,
        ms_init=None,
        ms_to_match='all',
        method='least_squares',
        multiply_x0=1.0,
        extend_symmetrically=0,
        max_nfev=500,
    ):
        """Optimize sextupole strengths to cancel ``DDx`` and ``DDpx``."""
        from abel.utilities.beam_physics import evolve_second_order_dispersion

        self.update_lattice()
        ls, inv_rs, ks = self.get_elements_arrays_from_lattice(dipoles=(True, 'inv_rhos'), quads=True)
        ms = np.zeros_like(ls)
        taus = np.zeros_like(ls)
        eval_counter = 0

        def residuals(params):
            nonlocal eval_counter
            ms_work = ms.copy()
            if ms_to_match == 'all':
                for i, index in enumerate(self.indices_sextupoles):
                    ms_work[index] = params[i]
            else:
                j = 0
                for i, index in enumerate(self.indices_sextupoles):
                    if i in ms_to_match:
                        ms_work[index] = params[j]
                        j += 1

            ms_, ks_, inv_rs_, taus_, ls_ = ms_work, ks, inv_rs, taus, ls
            for i in range(int(extend_symmetrically)):
                if i % 2 == 0:
                    ms_ = np.append(ms_, ms_work[::-1])
                    ls_ = np.append(ls_, ls[::-1])
                    ks_ = np.append(ks_, ks[::-1])
                    inv_rs_ = np.append(inv_rs_, inv_rs[::-1])
                    taus_ = np.append(taus_, taus[::-1])
                else:
                    ms_ = np.append(ms_, ms_work)
                    ls_ = np.append(ls_, ls)
                    ks_ = np.append(ks_, ks)
                    inv_rs_ = np.append(inv_rs_, inv_rs)
                    taus_ = np.append(taus_, taus)

            DD, DDp, _ = evolve_second_order_dispersion(ls=ls_, ks=ks_, inv_rhos=inv_rs_, ms=ms_, taus=taus_, fast=True)
            res = np.array([DD, DDp], dtype=float)
            if eval_counter % 5 == 0:
                print(f'func: {float(np.sum(res**2)):.4e}, eval: {eval_counter}             ', end='\r', flush=True)
            eval_counter += 1
            return res

        L = len(self.indices_sextupoles) if ms_to_match == 'all' else len(ms_to_match)
        if ms_init is not None:
            x0 = np.asarray(ms_init, dtype=float)
        else:
            x0 = np.array([-100.0 * (-multiply_x0 if i % 2 == 0 else multiply_x0) for i in range(L)], dtype=float)

        if method == 'least_squares':
            opt = least_squares(fun=residuals, x0=x0, method='trf', x_scale='jac', ftol=1e-8, xtol=1e-8, max_nfev=max_nfev)
        else:
            opt = minimize(fun=lambda p: float(np.sum(residuals(p)**2)), x0=x0, method=method, options={'gtol': 1e-4})
        print()
        print(opt)
        return opt.x

    # --------------------------------------------------
    # Lattice scaling (all SI: delay in [s], energy in [eV])
    # --------------------------------------------------
    def scale_lattice_energy_length(self, s_L, s_E, thick_quads=True, exact_delay=True):
        """
        Scale lattice lengths by ``s_L`` and nominal energy by ``s_E`` while
        keeping the total path-length delay [s] constant.

        Returns
        -------
        B_new : [T] float
            Updated dipole magnetic field that preserves the delay.
        """
        delay_target = self.get_delay()  # [s]
        old_B = self.B_dipole
        old_E = self._E_nom

        for element in self._lattice:
            element.ds *= s_L
        self.l_quads *= s_L
        self.l_dipole *= s_L

        for i in self.indices_quads:
            self._lattice[i].k /= s_L**2 if thick_quads else s_L

        for i in self.indices_sextupoles:
            if len(self._lattice[i].k_normal) > 2:
                self._lattice[i].k_normal[2] /= s_L**2

        self.E_nom = old_E * s_E
        B_approx = old_B * s_E / (s_L**1.5)

        if not exact_delay:
            self.set_B_field(B_approx)
            return B_approx

        def delay_residual(B):
            self.set_B_field(B)
            return self.get_delay() - delay_target

        B_low = B_approx * 0.2
        B_high = B_approx * 5.0
        f_low = delay_residual(B_low)
        f_high = delay_residual(B_high)

        tries = 0
        while f_low * f_high > 0 and B_low > 1e-8 and tries < 50:
            B_low *= 0.5
            f_low = delay_residual(B_low)
            tries += 1

        tries = 0
        while f_low * f_high > 0 and B_high < 1e6 and tries < 50:
            B_high *= 2.0
            f_high = delay_residual(B_high)
            tries += 1

        if f_low * f_high > 0:
            print("Warning: could not bracket delay root; using approximate B")
            self.set_B_field(B_approx)
            return B_approx

        result = root_scalar(delay_residual, bracket=[B_low, B_high], method='brentq')
        B_new = float(result.root)
        self.set_B_field(B_new)

        print(f"Scaled lattice: s_L={s_L}, s_E={s_E}")
        print(f"  B     : {old_B:.4f} -> {B_new:.4f} T")
        print(f"  E     : {old_E:.4e} -> {self.E_nom:.4e} eV")
        print(f"  Delay : {delay_target:.4e} s (target) -> {self.get_delay():.4e} s (actual)")
        print("  Re-optimize with match_lattice() for exact matching.")
        return B_new

    def scale_length_numerically(self, scale=1.0, delay=None, bounds=None, set_values=True):
        """
        Numerically tune uniform dipole lengths, bend angles, and drift lengths
        to achieve target projected length ``current_projected_length * scale`` [m]
        and target time delay ``delay`` [s].

        Parameters
        ----------
        scale : float, optional
            Target multiplier for the current projected longitudinal length.
        delay : [s] float, optional
            Target time delay in seconds. Defaults to current ``get_delay()``.
        bounds : list of 3 tuples, optional
            Bounds ``[(l_dip_min, l_dip_max), (phi_min, phi_max), (l_drift_min, l_drift_max)]``
            where lengths are in [m] and bend angle ``phi`` is in [rad].
        set_values : bool, optional
            If True, applies the solved geometry to ``self.lattice``.

        Returns
        -------
        x : ndarray of shape (3,)
            Solved ``[l_dipole, phi_abs, l_drift]``.
        """
        from abel.utilities.beam_physics import evolve_orbit

        self.update_lattice()
        target_proj = self.get_projected_length() * float(scale)
        target_delay = self.get_delay() if delay is None else float(delay)  # [s]

        dip_lens = [self._lattice[i].ds for i in self.indices_dipoles]
        dip_phis = [abs(self._lattice[i].phi) for i in self.indices_dipoles]
        dip_signs = [np.sign(self._lattice[i].phi) if self._lattice[i].phi != 0 else 1.0 for i in self.indices_dipoles]
        drift_indices = [i for i, el in enumerate(self._lattice) if el.kind == 'drift']
        drift_lens = [self._lattice[i].ds for i in drift_indices]

        x0 = np.array([
            float(np.mean(dip_lens)) if dip_lens else 1.0,
            float(np.mean(dip_phis)) if dip_phis else 0.3,
            float(np.mean(drift_lens)) if drift_lens else 0.5,
        ], dtype=float)

        dip_rel = [d / x0[0] for d in dip_lens] if dip_lens and x0[0] > 0 else []
        drift_rel = [d / x0[2] for d in drift_lens] if drift_lens and x0[2] > 0 else []

        if bounds is not None:
            lb = [b[0] for b in bounds]
            ub = [b[1] for b in bounds]
            ls_bounds = (lb, ub)
            x0 = np.clip(x0, np.asarray(lb) + 1e-9, np.asarray(ub) - 1e-9)
        else:
            ls_bounds = ([1e-3, 1e-4, 1e-3], [np.inf, np.pi / 2.0, np.inf])

        ls_base = np.array([el.ds for el in self._lattice], dtype=float)

        def geom_residuals(params):
            l_dip_mean, phi_abs, l_drift_mean = params
            ls_try = ls_base.copy()
            inv_rs_try = np.zeros_like(ls_try)
            for idx_list, (i_el, rel, sgn) in enumerate(zip(self.indices_dipoles, dip_rel, dip_signs)):
                l_d = l_dip_mean * rel
                ls_try[i_el] = l_d
                inv_rs_try[i_el] = (sgn * phi_abs) / l_d
            for i_el, rel in zip(drift_indices, drift_rel):
                ls_try[i_el] = l_drift_mean * rel

            _, evol = evolve_orbit(ls=ls_try, inv_rhos=inv_rs_try, plot=False)
            proj = evol[0, -1]
            dly = (np.sum(ls_try) - proj) / SI.c
            return np.array([
                (proj - target_proj) / max(abs(target_proj), 1.0),
                (dly - target_delay) / max(abs(target_delay), 1e-12),
            ], dtype=float)

        opt = least_squares(geom_residuals, x0=x0, bounds=ls_bounds, method='trf', x_scale='jac', ftol=1e-12, xtol=1e-12)

        if set_values:
            l_dip_mean, phi_abs, l_drift_mean = opt.x
            B_rho = self.get_magnetic_rigidity()
            for i_el, rel, sgn in zip(self.indices_dipoles, dip_rel, dip_signs):
                l_d = float(l_dip_mean * rel)
                phi_new = float(sgn * phi_abs)
                self._lattice[i_el].ds = l_d
                self._lattice[i_el].phi = phi_new
                self._lattice[i_el].B = phi_new * B_rho / l_d
            for i_el, rel in zip(drift_indices, drift_rel):
                self._lattice[i_el].ds = float(l_drift_mean * rel)
            if self.indices_dipoles:
                self.B_dipole = abs(self._lattice[self.indices_dipoles[0]].B)

        return opt.x

    # --------------------------------------------------
    # Plotting
    # --------------------------------------------------
    def plot_evolution(self):
        from matplotlib import pyplot as plt

        evol = self.evolution
        fig, axs = plt.subplots(3, 3)
        fig.set_figwidth(20)
        fig.set_figheight(12)
        col0, col1, col2 = "tab:gray", "tab:blue", "tab:orange"
        long_label = 'Location [m]'
        long_limits = [min(evol.location), max(evol.location)]

        axs[0, 0].plot(evol.location, evol.energy / 1e9, color=col1)
        axs[0, 0].set_ylabel('Energy [GeV]')
        axs[0, 0].set_xlabel(long_label)
        axs[0, 0].set_xlim(long_limits)

        axs[0, 1].plot(evol.location, abs(evol.charge[0]) * np.ones(evol.location.shape) * 1e9, ':', color=col0)
        axs[0, 1].plot(evol.location, abs(evol.charge) * 1e9, color=col1)
        axs[0, 1].set_ylabel('Charge [nC]')
        axs[0, 1].set_xlim(long_limits)
        axs[0, 1].set_ylim(0, abs(evol.charge[0]) * 1.3 * 1e9)

        axs[0, 2].plot(evol.location, evol.emit_ny * 1e6, color=col2)
        axs[0, 2].plot(evol.location, evol.emit_nx * 1e6, color=col1)
        axs[0, 2].set_ylabel('Emittance, rms [mm mrad]')
        axs[0, 2].set_xlim(long_limits)
        axs[0, 2].set_yscale('log')

        axs[1, 0].plot(evol.location, evol.rel_energy_spread * 1e2, color=col1)
        axs[1, 0].set_ylabel('Energy spread, rms [%]')
        axs[1, 0].set_xlabel(long_label)
        axs[1, 0].set_xlim(long_limits)
        axs[1, 0].set_yscale('log')

        axs[1, 1].plot(evol.location, evol.bunch_length * 1e6, color=col1)
        axs[1, 1].set_ylabel(r'Bunch length, rms [$\mathrm{\mu}$m]')
        axs[1, 1].set_xlabel(long_label)
        axs[1, 1].set_xlim(long_limits)

        axs[1, 2].plot(evol.location, evol.beta_y, color=col2)
        axs[1, 2].plot(evol.location, evol.beta_x, color=col1)
        axs[1, 2].set_ylabel('Beta function [m]')
        axs[1, 2].set_xlabel(long_label)
        axs[1, 2].set_xlim(long_limits)
        axs[1, 2].set_yscale('log')

        axs[2, 0].plot(evol.location, evol.y * 1e6, color=col2)
        axs[2, 0].plot(evol.location, evol.x * 1e6, color=col1)
        axs[2, 0].set_ylabel(r'Transverse offset [$\mathrm{\mu}$m]')
        axs[2, 0].set_xlabel(long_label)
        axs[2, 0].set_xlim(long_limits)

        axs[2, 1].plot(evol.location, evol.dispersion_y * 1e3, color=col2)
        axs[2, 1].plot(evol.location, evol.dispersion_x * 1e3, color=col1)
        axs[2, 1].set_ylabel('First-order dispersion [mm]')
        axs[2, 1].set_xlabel(long_label)
        axs[2, 1].set_xlim(long_limits)

        axs[2, 2].plot(evol.location, evol.beam_size_y * 1e6, color=col2)
        axs[2, 2].plot(evol.location, evol.beam_size_x * 1e6, color=col1)
        axs[2, 2].set_ylabel(r'Beam size, rms [$\mathrm{\mu}$m]')
        axs[2, 2].set_xlabel(long_label)
        axs[2, 2].set_xlim(long_limits)

        plt.show()

    def plot_simplified(self, return_end_values=False, ms=None, extend=False, plot=True, return_figs=False):
        from abel.utilities.beam_physics import (
            evolve_beta_function,
            evolve_dispersion,
            evolve_R56,
            evolve_second_order_dispersion,
        )

        self.update_lattice()
        ls, inv_rs, ks, ms_list = self.get_elements_arrays_from_lattice(
            dipoles=(True, 'inv_rhos'), quads=True, sext=True
        )
        taus = np.zeros_like(ls)
        if ms is not None:
            ms_list = np.zeros_like(ls)
            for i, index in enumerate(self.indices_sextupoles):
                ms_list[index] = ms[i]

        ls_, inv_rs_, ks_, ms_list_, taus_ = ls, inv_rs, ks, ms_list, taus
        for i in range(int(extend)):
            if i % 2 == 0:
                ls_ = np.append(ls_, ls[::-1])
                inv_rs_ = np.append(inv_rs_, inv_rs[::-1])
                ks_ = np.append(ks_, ks[::-1])
                ms_list_ = np.append(ms_list_, ms_list[::-1])
                taus_ = np.append(taus_, taus[::-1])
            else:
                ls_ = np.append(ls_, ls)
                inv_rs_ = np.append(inv_rs_, inv_rs)
                ks_ = np.append(ks_, ks)
                ms_list_ = np.append(ms_list_, ms_list)
                taus_ = np.append(taus_, taus)

        res_bx = evolve_beta_function(ls=ls_, ks=ks_, inv_rhos=inv_rs_, beta0=self.beta0_x, alpha0=self.alpha0_x, plot=plot, return_fig=plot)
        res_by = evolve_beta_function(ls=ls_, ks=-ks_, beta0=self.beta0_y, alpha0=self.alpha0_y, plot=plot, plane='y', return_fig=plot)
        res_D = evolve_dispersion(ls=ls_, ks=ks_, inv_rhos=inv_rs_, Dx0=self.Dx0, Dpx0=self.Dpx0, plot=plot, high_res=True, return_fig=plot)
        res_R56 = evolve_R56(ls=ls_, ks=ks_, inv_rhos=inv_rs_, Dx0=self.Dx0, Dpx0=self.Dpx0, R560=self.R560, plot=plot, high_res=True, evolution_disp=res_D[2], return_fig=plot)
        DD, DDp, _ = evolve_second_order_dispersion(ls=ls_, ks=ks_, inv_rhos=inv_rs_, plot=plot, ms=ms_list_, taus=taus_)

        beta_x, alpha_x = res_bx[0], res_bx[1]
        beta_y, alpha_y = res_by[0], res_by[1]
        D, Dp = res_D[0], res_D[1]
        R56 = res_R56[0]

        if return_end_values:
            return beta_x, alpha_x, beta_y, alpha_y, D, Dp, R56, DD, DDp
        if return_figs and plot:
            return res_bx[3], res_by[3], res_D[3], res_R56[2]
