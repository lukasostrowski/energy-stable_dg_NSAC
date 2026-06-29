import sympy as sym
import dolfin as df


ccode = lambda *args, **kwargs: (
    sym.ccode(*args, **kwargs).replace("M_PI", "pi").replace("log", "std::log")
)


def NSAC_mansol(params, *args, **kwargs):
    # model related functions
    def h(phi):
        return 3.0 * phi**2 - 2.0 * phi**3

    def dh(phi):
        return 6.0 * phi * (1.0 - phi)

    def doublewell(phi):
        return params.Aconst * phi**2 * (1.0 - phi) ** 2

    def ddoublewell(phi):
        return params.Aconst * 2.0 * phi * (2.0 * phi**2 - 3.0 * phi + 1.0)

    def rhofL(rho):
        aL = params.EOS.pLa
        bL = params.EOS.pLb
        cL = params.EOS.pLc

        return aL * rho * sym.ln(rho) + (bL - aL) * rho + cL

    def drhofL(rho):
        aL = params.EOS.pLa
        bL = params.EOS.pLb

        return aL * sym.ln(rho) + bL

    def rhofV(rho):
        aV = params.EOS.pVa
        bV = params.EOS.pVb
        cV = params.EOS.pVc

        return aV * rho * sym.ln(rho) + (bV - aV) * rho + cV

    def drhofV(rho):
        aV = params.EOS.pVa
        bV = params.EOS.pVb

        return aV * sym.ln(rho) + bV

    def rhopsi(rho, phi):
        return h(phi) * rhofL(rho) + (1.0 - h(phi)) * rhofV(rho)

    def drhopsidc(rho, phi):
        return dh(phi) * (rhofL(rho) - rhofV(rho))

    def pL(rho):
        return -rhofL(rho) + rho * drhofL(rho)

    def pV(rho):
        return -rhofV(rho) + rho * drhofV(rho)

    def pressure(rho, phi):
        return h(phi) * pL(rho) + (1.0 - h(phi)) * pV(rho)

    def viscosity(phi):
        return h(phi) * params.viscosity_L + (1.0 - h(phi)) * params.viscosity_V

    # space and time variable
    x = sym.Symbol("x[0]", real=True)
    t = sym.Symbol("t", nonnegative=True)
    # exact solution
    rho = 0.5 * sym.cos(5.0 * sym.pi * t) * sym.cos(2.0 * sym.pi * x) + 1.5
    phi = 0.5 * sym.cos(5.0 * sym.pi * t) * sym.cos(2.0 * sym.pi * x) + 0.5
    v = sym.cos(5.0 * sym.pi * t) * sym.cos(4.0 * sym.pi * x)
    sigma = sym.diff(phi, x)
    mu = ddoublewell(phi) + drhopsidc(rho, phi) - params.gamma * sym.diff(phi, x, x)
    tau = h(phi) * drhofL(rho) + (1.0 - h(phi)) * drhofV(rho) + 0.5 * v**2

    rho_code = ccode(rho)
    phi_code = ccode(phi)
    v_code = ccode(v)
    mu_code = ccode(mu)
    tau_code = ccode(tau)
    sigma_code = ccode(sigma)

    # source terms
    S1 = sym.diff(rho, t) + sym.diff(rho * v, x)

    S1_code = ccode(S1)

    S2 = (
        rho * sym.diff(v, t)
        + sym.diff(rho * v**2, x)
        - sym.diff(rho * v, x) * v
        - 0.5 * rho * sym.diff(v**2, x)
        + rho * sym.diff(tau, x)
        - sym.diff(viscosity(phi) * sym.diff(v, x), x)
        - mu * sym.diff(phi, x)
    )

    S2_code = ccode(S2)

    S3 = sym.diff(phi, t) + v * sym.diff(phi, x) + params.mobil * mu / rho

    S3_code = ccode(S3)

    kwargs1 = kwargs.copy()
    kwargs1["element"] = params.element
    del kwargs1["degree"]

    return [
        df.Expression(rho_code, *args, **kwargs),
        df.Expression((v_code,), *args, **kwargs1),
        df.Expression(phi_code, *args, **kwargs),
        df.Expression(mu_code, *args, **kwargs),
        df.Expression(tau_code, *args, **kwargs),
        df.Expression((sigma_code,), *args, **kwargs1),
        df.Expression(S1_code, *args, **kwargs),
        df.Expression((S2_code,), *args, **kwargs1),
        df.Expression(S3_code, *args, **kwargs),
    ]


class Params(object):
    pass
