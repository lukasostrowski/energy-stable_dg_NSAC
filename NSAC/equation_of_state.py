"""This module contains classes for different EOS."""

import dolfin as df


class stiffened_gas:
    """
    Stiffened gas EOS for both phases.

    Free energy (X = L/V):
    rhof_X = pXa*rho*ln(rho) + (pXb - pXa)*rho + pXc

    Corresponding hydrodynamic pressure:
    p_X = pXa*rho - pXc

    Parameter liquid phase: pLa, pLb, pLc
    Parameter vapor phase:  pVa, pVb, pVc
    """

    def __init__(self, pLa, pLb, pLc, pVa, pVb, pVc):
        self.__name__ = "stiffened gas"
        self.pLa = pLa
        self.pLb = pLb
        self.pLc = pLc
        self.pVa = pVa
        self.pVb = pVb
        self.pVc = pVc

    # liquid free energy
    def rhof_L(self, rho):
        return self.pLa * rho * df.ln(rho) + (self.pLb - self.pLa) * rho + self.pLc

    def drhof_L(self, rho):
        return self.pLa * df.ln(rho) + self.pLb

    def d3rhof_L(self, rho):
        return -self.pLa / rho**2

    def d5rhof_L(self, rho):
        return -6.0 * self.pLa / rho**4

    # vapor free energy
    def rhof_V(self, rho):
        return self.pVa * rho * df.ln(rho) + (self.pVb - self.pVa) * rho + self.pVc

    def drhof_V(self, rho):
        return self.pVa * df.ln(rho) + self.pVb

    def d3rhof_V(self, rho):
        return -self.pVa / rho**2

    def d5rhof_V(self, rho):
        return -6.0 * self.pVa / rho**4
