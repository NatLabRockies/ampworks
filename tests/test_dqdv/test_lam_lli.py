import numpy as np
import ampworks as amp


def _make_fit_table(x, x_std, Ah=2.0):
    table = amp.dqdv.DqdvFitTable()
    result = amp.dqdv.DqdvFitResult(
        Ah=Ah,
        fun=0.0,
        success=True,
        message='ok',
        x=np.asarray(x, dtype=float),
        x_std=np.asarray(x_std, dtype=float),
        x_map=['xn0', 'xn1', 'xp0', 'xp1', 'iR'],
    )
    table.append(result)
    return table


def test_lli_std_uses_xp1_std():
    x = [0.05, 0.85, 0.10, 0.90, 0.0]
    Ah = 2.0
    xn0, xn1, xp0, xp1, _ = x

    Qn = Ah / (xn1 - xn0)
    Qp = Ah / (xp1 - xp0)
    dQn = Ah / (xn1 - xn0)**2
    dQp = Ah / (xp1 - xp0)**2
    inv = xn0 * Qn + (1.0 - xp0) * Qp

    # Only xp1_std non-zero: must produce non-zero LLI_std
    xp1_std = 0.02
    deg_xp1 = amp.dqdv.calc_lam_lli(
        _make_fit_table(x, [0.0, 0.0, 0.0, xp1_std, 0.0], Ah=Ah),
    )
    expected_xp1 = ((1.0 - xp0) * dQp * xp1_std) / inv
    assert np.isclose(deg_xp1.df['LLI_std'].iloc[0], expected_xp1)

    # Only xn1_std non-zero: must only reflect the xn1 sensitivity term
    xn1_std = 0.03
    deg_xn1 = amp.dqdv.calc_lam_lli(
        _make_fit_table(x, [0.0, xn1_std, 0.0, 0.0, 0.0], Ah=Ah),
    )
    expected_xn1 = (xn0 * dQn * xn1_std) / inv
    assert np.isclose(deg_xn1.df['LLI_std'].iloc[0], expected_xn1)

    # All four stoichiometry stds non-zero
    stds = [0.01, 0.02, 0.03, 0.04, 0.0]
    deg_all = amp.dqdv.calc_lam_lli(_make_fit_table(x, stds, Ah=Ah))
    expected_inv_std = np.sqrt(
        ((Qn + xn0 * dQn) * stds[0])**2
        + ((xn0 * dQn) * stds[1])**2
        + ((-Qp + (1.0 - xp0) * dQp) * stds[2])**2
        + (((1.0 - xp0) * dQp) * stds[3])**2
    )
    assert np.isclose(deg_all.df['LLI_std'].iloc[0], expected_inv_std / inv)
