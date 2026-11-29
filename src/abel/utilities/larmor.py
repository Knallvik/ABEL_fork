# This file is part of ABEL
# Copyright 2025, The ABEL Authors
# Authors: C.A.Lindstrøm(1), J.B.B.Chen(1), O.G.Finnerud(1), D.Kalvik(1), E.Hørlyk(1), A.Huebl(2), K.N.Sjobak(1), E.Adli(1)
# Affiliations: 1) University of Oslo, 2) LBNL
# License: GPL-3.0-or-later

import numpy as np
import scipy.constants as SI

const = SI.e**2 / (6 * np.pi * SI.epsilon_0 * SI.c)


def larmor_formula(s, xp, yp, gammas):
    """
    Compute the relativistic Larmor radiated power per unit length [J/m]
    along a particle trajectory from transverse angles ``xp``, ``yp`` and
    Lorentz factor ``gammas``.

    Parameters
    ----------
    s : [m] 1D float ndarray
        Longitudinal positions along the trajectory (uniformly spaced).

    xp, yp : [rad] 1D float ndarray
        Horizontal and vertical particle angles ``dx/ds`` and ``dy/ds``.

    gammas : 1D float ndarray
        Relativistic Lorentz factor at each position ``s``.

    Returns
    -------
    z : [m] 1D float ndarray
        Midpoint longitudinal positions.

    P : [J/m] 1D float ndarray
        Radiated energy per unit length at each midpoint.
    """
    s = np.asarray(s, dtype=float)
    xp = np.asarray(xp, dtype=float)
    yp = np.asarray(yp, dtype=float)
    gammas = np.asarray(gammas, dtype=float)

    dz = np.diff(s)
    z = 0.5 * (s[1:] + s[:-1])
    gamma = 0.5 * (gammas[1:] + gammas[:-1])
    d_beta_x = np.diff(xp) / dz
    d_beta_y = np.diff(yp) / dz

    # 1/c transforms [J/s] to [J/m]
    P = (1.0 / SI.c) * const * np.power(gamma, 4) * SI.c**2 * (np.power(d_beta_x, 2) + np.power(d_beta_y, 2))

    return z, P


def mean_larmor_formula(s, n0, gammas, rx, ry):
    """
    Compute the analytical mean betatron radiation energy loss [J] in a
    uniform ion column of plasma density ``n0`` for oscillation amplitudes
    ``rx`` and ``ry``.

    Parameters
    ----------
    s : [m] float or ndarray
        Longitudinal propagation distance(s).

    n0 : [m^-3] float
        Plasma density.

    gammas : float or ndarray
        Relativistic Lorentz factor(s).

    rx, ry : [m] float or ndarray
        Transverse betatron oscillation amplitudes in x and y.

    Returns
    -------
    s : [m] float or ndarray
        Longitudinal propagation distance(s).

    E_loss : [J] float or ndarray
        Mean radiated energy loss.
    """
    wp = np.sqrt(n0 * SI.e**2 / (SI.m_e * SI.epsilon_0))
    kp = wp / SI.c
    k_beta = kp / np.sqrt(2 * gammas)
    E_loss = SI.e**2 * s / (12 * np.pi * SI.epsilon_0) * (gammas * k_beta)**4 * (rx**2 + ry**2)

    return s, E_loss
