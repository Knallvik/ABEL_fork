# This file is part of ABEL
# Copyright 2025, The ABEL Authors
# Authors: C.A.Lindstrøm(1), J.B.B.Chen(1), O.G.Finnerud(1), D.Kalvik(1), E.Hørlyk(1), A.Huebl(2), K.N.Sjobak(1), E.Adli(1)
# Affiliations: 1) University of Oslo, 2) LBNL
# License: GPL-3.0-or-later
#
# Default lattice parameters based on:
# D. Kalvik et al., "Driver-delay chicanes for a multistage plasma-based accelerator facility",
# J. Phys.: Conf. Ser. 3266 (2026) 012007, doi:10.1088/1742-6596/3266/1/012007.

import warnings
import numpy as np

from abel.classes.bds.impl.driver_delay import DriverDelaySystem


class DriverDelaySystemImpactX(DriverDelaySystem):
    """
    Driver delay-chicane beam delivery system tracked with ImpactX.

    Inherits the default 8-dipole, 9-quadrupole chicane and all pure-Python
    lattice construction, geometry, scaling, and optics matching functionality
    from :class:`DriverDelaySystem`, and instantiates ImpactX elements on
    demand inside :meth:`get_impactx_lattice` so the object remains fully
    pickleable for ABEL ``Runnable`` / ``scan`` / ``DriverComplex`` workflows.

    CSR and ISR are modeled strictly using ImpactX's physics wake/radiation
    models via ``enable_csr`` and ``enable_isr``.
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
        keep_data=False,
        enable_space_charge=False,
        enable_csr=False,
        enable_isr=False,
        isr_on_ref_part=True,
        layoutnr=1,
        l_diag=2.0,
        l_gap=1.0,
        l_sext=0.1,
        add_sextupoles=False,
        full_cell=True,
        use_monitors=False,
        x0=10,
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
        super().__init__(
            E_nom=E_nom,
            delay_per_stage=delay_per_stage,
            length_stage=length_stage,
            num_stages=num_stages,
            ks=ks,
            B_dipole=B_dipole,
            l_dipole=l_dipole,
            l_quads=l_quads,
            l_kick=l_kick,
            element_gap=element_gap,
            dipole_asymmetry=dipole_asymmetry,
            l_diag=l_diag,
            l_gap=l_gap,
            l_sext=l_sext,
            add_sextupoles=add_sextupoles,
            full_cell=full_cell,
            lattice=lattice,
            ns=ns,
            beta0_x=beta0_x,
            beta0_y=beta0_y,
            alpha0_x=alpha0_x,
            alpha0_y=alpha0_y,
            Dx0=Dx0,
            Dpx0=Dpx0,
            R560=R560,
            k_bound=k_bound,
        )
        self.keep_data = keep_data
        self.enable_space_charge = enable_space_charge
        self.enable_csr = enable_csr
        self.enable_isr = enable_isr
        self.isr_on_ref_part = isr_on_ref_part
        self.use_monitors = use_monitors
        self.layoutnr = layoutnr
        self.x0 = x0

    def get_impactx_lattice(self):
        """
        Build a fresh list of ``impactx.elements`` from the pure-Python
        :attr:`lattice`.
        """
        from impactx import elements

        self.update_lattice()
        impactx_lattice = []
        monitor = elements.BeamMonitor(name='monitor', backend='h5', encoding='g') if self.use_monitors else None

        if monitor is not None:
            impactx_lattice.append(monitor)

        for el in self.lattice:
            if el.kind == 'dipole':
                impactx_lattice.append(
                    elements.ExactSbend(
                        name=el.name,
                        ds=el.ds,
                        phi=np.rad2deg(el.phi),
                        B=el.B,
                        nslice=el.nslice,
                    )
                )
            elif el.kind == 'quad':
                impactx_lattice.append(
                    elements.ExactQuad(
                        name=el.name,
                        ds=el.ds,
                        k=el.k,
                        nslice=el.nslice,
                    )
                )
            elif el.kind == 'sextupole':
                impactx_lattice.append(
                    elements.ExactMultipole(
                        name=el.name,
                        ds=el.ds,
                        k_normal=list(el.k_normal),
                        k_skew=list(el.k_skew),
                        nslice=el.nslice,
                    )
                )
            elif el.kind == 'drift':
                impactx_lattice.append(
                    elements.ExactDrift(
                        name=el.name,
                        ds=el.ds,
                        nslice=el.nslice,
                    )
                )
            else:
                raise ValueError(f"Unsupported LatticeElement kind: '{el.kind}'")

            if monitor is not None:
                impactx_lattice.append(monitor)

        return impactx_lattice

    def track(self, beam0, savedepth=0, runnable=None, verbose=False, plot=False):
        """Track ``beam0`` through the delay chicane using ImpactX."""
        from abel.wrappers.impactx.impactx_wrapper import run_impactx

        self.update_lattice()

        if plot:
            from abel.utilities.beam_physics import (
                evolve_beta_function,
                evolve_dispersion,
                evolve_R56,
                evolve_second_order_dispersion,
            )
            ls, inv_rs, ks, ms = self.get_elements_arrays_from_lattice(
                dipoles=(True, 'inv_rhos'), quads=True, sext=True
            )
            taus = np.zeros_like(ls)
            evolve_beta_function(ls, ks, beta0=beam0.beta_x(), inv_rhos=inv_rs, alpha0=beam0.alpha_x(), plot=True)
            evolve_beta_function(ls, -ks, beta0=beam0.beta_y(), alpha0=beam0.alpha_y(), plot=True)
            _, _, evo_D = evolve_dispersion(ls, inv_rs, ks, Dx0=0.0, Dpx0=0.0, high_res=True, plot=True)
            evolve_second_order_dispersion(ls, inv_rhos=inv_rs, ks=ks, ms=ms, taus=taus, plot=True)
            evolve_R56(ls, inv_rs, ks, Dx0=0.0, Dpx0=0.0, high_res=True, evolution_disp=evo_D, plot=True)

        keep_data = self.keep_data
        if keep_data and runnable is None:
            warnings.warn(
                "DriverDelaySystemImpactX.keep_data=True requires a Runnable; falling back to keep_data=False.",
                RuntimeWarning,
            )
            keep_data = False

        impactx_lattice = self.get_impactx_lattice()
        beam, evol = run_impactx(
            impactx_lattice,
            beam0,
            nom_energy=self.E_nom,
            verbose=verbose,
            runnable=runnable,
            keep_data=keep_data,
            save_beams=self.use_monitors,
            space_charge=self.enable_space_charge,
            csr=self.enable_csr,
            isr=self.enable_isr,
            isr_on_ref_part=self.isr_on_ref_part,
        )

        self.evolution = evol
        return super().track(beam, savedepth, runnable, verbose)
