"""No hard-coded levels: every interval, test level, band, power and threshold is an argument the user can set.

1. A lint over src/fgta_wq: the usual level and critical-value literals (0.05, 0.95, 1.96, 1.92, ...) may appear only
   as a default argument, a dataclass field default, a module-level UPPERCASE constant, or on a line marked
   `# level-ok: <reason>` (a definition such as t90 = time to 10%, a field whose name states its level such as
   ci95, a search grid, or figure layout).
2. Behaviour: asking for another level changes the result the way it should, and the default equals asking for it.
"""
import ast
import pathlib

import numpy as np
import pytest

import fgta_wq as fw
from fgta_wq import memory as mm
from fgta_wq.covariance import simulate_daily

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "fgta_wq"
SUSPECT = {0.05, 0.95, 0.025, 0.975, 0.9, 0.1, 0.01, 0.99, 0.005, 0.995, 0.8, 0.2, 1.92, 1.96, 3.84, 2.576, 1.645}
LAYOUT_CALLS = {"text", "subplots_adjust", "suptitle", "annotate", "fill_between", "scatter", "plot", "set_ylim",
                "legend", "axvspan", "axhline", "axvline", "grid", "dict", "add_axes", "figure", "subplots", "bar",
                "barh", "errorbar", "add_argument"}


def _allowed_nodes(tree):
    ok = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for d in node.args.defaults + node.args.kw_defaults:
                if d is not None:
                    ok.update(id(n) for n in ast.walk(d))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            ok.update(id(n) for n in ast.walk(node.value))
        elif isinstance(node, ast.Assign) and node.col_offset == 0:
            names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
            if names and all(nm.isupper() for nm in names):
                ok.update(id(n) for n in ast.walk(node.value))
        elif isinstance(node, ast.Call):
            f = node.func
            if getattr(f, "attr", getattr(f, "id", "")) in LAYOUT_CALLS:
                ok.update(id(n) for n in ast.walk(node))
    return ok


def test_no_hard_coded_levels_in_package():
    bad = []
    for path in sorted(SRC.glob("*.py")):
        src = path.read_text()
        tree, lines = ast.parse(src), src.splitlines()
        ok = _allowed_nodes(tree)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, float) and node.value in SUSPECT
                    and id(node) not in ok and "level-ok" not in lines[node.lineno - 1]):
                bad.append(f"{path.name}:{node.lineno}: {lines[node.lineno - 1].strip()}")
    assert not bad, ("hard-coded level or critical value; make it an argument (or a named, documented constant used "
                     "only as a default), or mark a definition with '# level-ok: reason':\n" + "\n".join(bad))


def test_no_fixed_percent_labels_in_text():
    """Statements must print the level they were computed at, not a fixed '95%' or '90%'."""
    bad = []
    for path in sorted(SRC.glob("*.py")):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            s = line.split("#")[0]
            if ('f"' in s or "f'" in s or '"' in s) and any(k in s for k in ("(95% ", "(90% ", " 95% range", " 90% band",
                                                                              "[90% band]", "95% CI", "90% CI")):
                if "level-ok" not in line:
                    bad.append(f"{path.name}:{i}: {line.strip()}")
    assert not bad, "fixed level in a printed statement:\n" + "\n".join(bad)


# ----------------------------------------------------------------------------- behaviour
@pytest.fixture(scope="module")
def record():
    rng = np.random.default_rng(11)
    nd, off = 365 * 14, 365 * 4
    lq = simulate_daily(0.9, nd, rng)
    lq = (lq - lq.mean()) / lq.std()
    t = np.unique(np.rint(off + np.arange(110) * 365.25 / 12 + rng.uniform(-8, 8, 110)).astype(int)).astype(float)
    y = -0.3 * lq[t.astype(int)] + 0.15 * rng.standard_normal(t.size) + 0.1 * simulate_daily(1.0, nd, rng)[t.astype(int)]
    X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
    return t, y, X0, np.arange(nd), np.exp(lq), lq


def _nested(a, b):
    return a[0] <= b[0] + 1e-12 and b[1] <= a[1] + 1e-12


def test_beta_interval_levels(record):
    t, y, X0, *_ = record
    f = fw.estimate_beta(t, y, X0)
    assert f.beta_ci(0.95) == pytest.approx(f.beta_ci95)
    assert f.beta_post_ci(0.90) == pytest.approx(f.beta_post_ci90)
    assert _nested(f.beta_ci(0.99), f.beta_ci(0.95)) and _nested(f.beta_ci(0.95), f.beta_ci(0.80))
    assert f.beta_ci(0.99) != f.beta_ci(0.80)
    with pytest.raises(ValueError):
        f.beta_ci(1.0)


def test_profile_cut_is_exact_chi_square():
    from scipy.stats import chi2
    for lv in (0.8, 0.9, 0.95, 0.99):
        assert mm.profile_cut(lv) == pytest.approx(chi2.ppf(lv, 1) / 2)


def test_flow_memory_level_follows_alpha_and_can_be_set(record):
    t, y, X0, qd, q, _ = record
    a = fw.flow_memory(t, y, qd, q, B=0, rng=1)
    b = fw.flow_memory(t, y, qd, q, B=0, rng=1, level=0.95)
    c = fw.flow_memory(t, y, qd, q, B=0, rng=1, alpha=0.10)
    assert a.level == 0.95 and a.tau_ci == b.tau_ci and c.level == pytest.approx(0.90)
    assert _nested(a.interval(0.99)[0], a.interval(0.80)[0])
    assert a.interval(0.95)[0] == a.tau_ci
    assert "95% range" in a.statement() or not a.detected
    # B = 0: detection uses the chi-square cut at 1 - alpha
    assert a.detected == bool(a.gain > mm.profile_cut(0.95)) and c.detected == bool(c.gain > mm.profile_cut(0.90))


def test_ttd_and_washout_levels(record):
    t, y, X0, _, _, lq = record
    X = np.column_stack([X0, lq[t.astype(int)]])
    p = mm.ttd_profile(t, y, X)
    p99 = mm.ttd_profile(t, y, X, level=0.99)
    assert p.level == 0.95 and p.interval(0.95)[0] == p.tau0_ci
    assert p99.tau0_ci == p.interval(0.99)[0] and _nested(p99.tau0_ci, p.tau0_ci)
    assert "99% range" in p99.summary()
    assert mm.pool_ttd([p, p], level=0.8).level == 0.8
    e = mm.washout_envelope(p, level=0.8)
    assert e.level == 0.8 and "80% range" in e.statement() or e.open_slow or e.open_fast


def test_load_apportionment_levels(record):
    t, y, _, qd, q, _ = record
    c = 10 ** (y + 1)
    qs = np.interp(t, qd, q)
    la = mm.load_apportionment(t, c, qs, B=29, rng=2)
    assert la.level == 0.95 and la.interval(0.95) == pytest.approx(la.conc_share_ci)
    assert _nested(la.interval(0.99), la.interval(0.80))
    la90 = mm.load_apportionment(t, c, qs, B=29, rng=2, level=0.9)
    assert la90.conc_share_ci == pytest.approx(la.interval(0.9)) and "90% range" in la90.statement()


def test_bands_levels(record):
    t, y, _, _, _, lq = record
    d = {"day": np.arange(int(t.min()), int(t.max()) + 1), "flow": lq[int(t.min()):int(t.max()) + 1][:, None]}
    db = fw.decompose_bands(t, y, blocks={"flow": lq[t.astype(int)][:, None]}, daily=d, B=30, rng=4)
    assert db.probs == (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
    db2 = fw.decompose_bands(t, y, blocks={"flow": lq[t.astype(int)][:, None]}, daily=d, B=30, rng=4,
                             band_levels=(0.8,), coef_level=0.8)
    assert db2.probs == (0.1, 0.5, 0.9)
    k = next(iter(db.coef))
    assert _nested(db.coef[k][0, 1:], db2.coef[k][0, 1:])
    with pytest.raises(ValueError):
        db2._idx(0.9)


def test_regional_levels():
    rng = np.random.default_rng(1)
    t = np.arange(0, 12 * 365, 30.44)
    X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
    sites = {f"s{k}": (t, 0.2 * rng.standard_normal(t.size) + 0.1 * simulate_daily(1.0, 13 * 365, rng)[t.astype(int)],
                       X0, fw.trend_column(t)) for k in range(3)}
    r = fw.regional_test(sites, B=39, rng=5)
    assert r.beta_mu_ci(0.95) == pytest.approx(r.beta_mu_ci95)
    assert r.common.ci(0.95) == pytest.approx(r.common.ci95) and r.naive.ci(0.95) == pytest.approx(r.naive.ci95)
    assert _nested(r.beta_mu_ci(0.99), r.beta_mu_ci(0.8))
    assert np.allclose(r.beta_pooled_ci(0.9), [s.beta_pooled_ci90 for s in r.sites])
    assert "80% CI" in r.table(level=0.8)


def test_compare_alpha_sets_every_level():
    from fgta_wq.compare import compare_sites
    from test_fgta_wq import _site
    a, b = _site(0.5, 11, years=12), _site(1.2, 12, years=12)
    r = compare_sites(a, b, B=39, rng=1, memory=False)
    r10 = compare_sites(a, b, B=39, rng=1, memory=False, alpha=0.10)
    pr, fl = r.persistence, r.flow
    assert pr.interval(0.95)[0] == pytest.approx(pr.delta_ci) and fl.interval(0.95) == pytest.approx(fl.delta_ci)
    assert r10.persistence.delta_ci == pytest.approx(pr.interval(0.90)[0])
    assert r10.flow.delta_ci == pytest.approx(fl.interval(0.90))
    assert "90% interval" in r10.statement() and "95% interval" in r.statement()
    assert r10.persistence.p_value == pr.p_value         # the p-value does not depend on alpha
