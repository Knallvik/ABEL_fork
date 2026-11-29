# This file is part of ABEL
# Copyright 2025, The ABEL Authors
# Authors: C.A.Lindstrøm(1), J.B.B.Chen(1), O.G.Finnerud(1), D.Kalvik(1), E.Hørlyk(1), A.Huebl(2), K.N.Sjobak(1), E.Adli(1)
# Affiliations: 1) University of Oslo, 2) LBNL
# License: GPL-3.0-or-later

import numpy as np
import scipy.constants as SI
from abel.classes.source.source import Source
from abel.classes.beam import Beam


class SourceSingleParticle(Source):
    """
    Source that generates a single-particle ``Beam`` for test-particle tracking
    (e.g., inside :class:`StageHipace <abel.StageHipace>`).

    Inherits all attributes from :class:`Source <abel.Source>`.

    Parameters
    ----------
    length : [m] float, optional
        Physical length of the source. Defaults to ``0.0``.

    energy : [eV] float, optional
        Kinetic/total energy of the single particle. Defaults to ``None``.

    charge : [C] float, optional
        Particle charge. Defaults to ``-SI.e`` (single electron).

    z : [m] float, optional
        Longitudinal position offset. Defaults to ``0.0``.

    x : [m] float, optional
        Horizontal position offset. Defaults to ``0.0``.

    y : [m] float, optional
        Vertical position offset. Defaults to ``0.0``.

    xp : [rad] float, optional
        Horizontal angle ``dx/ds``. Defaults to ``0.0``.

    yp : [rad] float, optional
        Vertical angle ``dy/ds``. Defaults to ``0.0``.

    wallplug_efficiency : float, optional
        Wallplug energy efficiency. Defaults to ``1``.

    accel_gradient : [V/m] float, optional
        Acceleration gradient used to compute source length if set. Defaults to
        ``None``.
    """

    def __init__(self, length=0.0, energy=None, charge=-SI.e, z=0.0, x=0.0, y=0.0, xp=0.0, yp=0.0, wallplug_efficiency=1, accel_gradient=None):
        super().__init__(
            length=length,
            charge=charge,
            energy=energy,
            accel_gradient=accel_gradient,
            wallplug_efficiency=wallplug_efficiency,
            x_offset=x,
            y_offset=y,
            x_angle=xp,
            y_angle=yp,
        )
        self.z_offset = z  # [m]

    @property
    def x(self):
        return self.x_offset

    @x.setter
    def x(self, value):
        self.x_offset = value

    @property
    def y(self):
        return self.y_offset

    @y.setter
    def y(self, value):
        self.y_offset = value

    @property
    def z(self):
        return self.z_offset

    @z.setter
    def z(self, value):
        self.z_offset = value

    @property
    def xp(self):
        return self.x_angle

    @xp.setter
    def xp(self, value):
        self.x_angle = value

    @property
    def yp(self):
        return self.y_angle

    @yp.setter
    def yp(self, value):
        self.y_angle = value

    def track(self, _=None, savedepth=0, runnable=None, verbose=False):
        """
        Generate the single-particle :class:`Beam <abel.Beam>`.
        """
        if self.energy is None:
            raise ValueError("SourceSingleParticle.energy must be set before tracking.")

        # make empty beam
        beam = Beam()

        # create phase space at transverse origin; Source.track() applies
        # x_offset, y_offset, x_angle, y_angle and any configured jitter once.
        beam.set_phase_space(
            xs=np.array([0.0], dtype=float),
            ys=np.array([0.0], dtype=float),
            zs=np.array([self.z_offset], dtype=float),
            xps=np.array([0.0], dtype=float),
            yps=np.array([0.0], dtype=float),
            Es=np.array([self.energy], dtype=float),
            Q=self.charge,
        )

        return super().track(beam, savedepth, runnable, verbose)

    def get_length(self):
        if self.accel_gradient is not None:
            return self.energy / self.accel_gradient
        else:
            return self.length

    def get_charge(self):
        return self.charge

    def get_energy(self):
        return self.energy

    def energy_efficiency(self):
        return self.wallplug_efficiency
