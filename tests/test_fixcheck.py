import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from fgta_wq import fixcheck as fc  # noqa: E402
from fgta_wq.covariance import cov_matrix, lag_matrix  # noqa: E402


def record(years=8, ratio=2.0, noise=0.1, seed=0, start="2016-01-15"):
    d = pd.date_range(start, periods=int(12 * years), freq="MS") + pd.Timedelta(days=14)
    r = np.random.default_rng(seed)
    u = 10 ** (r.normal(0, .3, len(d)) - 2)
    return d, u, u * ratio * 10 ** r.normal(0, noise, len(d))


def test_big_clear_effect_is_yes_and_no_effect_is_no():
    r = fc.check(*record(ratio=5))
    assert r["verdict"].startswith("Yes") and 4 < r["ratio"] < 6 and r["whole_effect"] == pytest.approx(80, abs=4)
    assert fc.check(*record(ratio=.9))["verdict"].startswith("No: no effect")
    assert fc.check(*record(ratio=1.03, noise=.3))["verdict"].startswith("No")


def test_longer_wait_needs_a_smaller_fall():
    d, u, w = record(ratio=1.5, noise=.2)
    assert fc.check(d, u, w, years=8)["need"] < fc.check(d, u, w, years=2)["need"]


def test_clarity_is_turned_round():
    d, u, w = record(ratio=.5)
    T = pd.DataFrame(dict(pair="a", indicator="Clarity (BDISC)", date=d, upstream=u, downstream=w))
    r = fc.check_table(T).iloc[0]
    assert 1.8 < r.ratio < 2.2 and r.verdict.startswith(("Yes", "Only"))


def test_workers_give_the_same_table():
    d, u, w = record(ratio=1.5)
    T = pd.concat([pd.DataFrame(dict(pair=p, indicator="TN", date=d, upstream=u, downstream=w * k))
                   for p, k in (("a", 1), ("b", 2))])
    pd.testing.assert_frame_equal(fc.check_table(T, B=99), fc.check_table(T, workers=2, B=99))


def test_limits_are_levelled_and_too_many_refused():
    y, lt = fc._log10(["<0.01", "0.004", "<0.002", "0.02"])
    assert lt.tolist() == [True, True, True, False] and np.ptp(y[:3]) == 0
    d, u, w = record()
    w = w.astype(object)
    w[::2] = "<0.001"
    assert "below the limit" in fc.check(d, u, w)["verdict"]


def test_too_short_and_missing_columns():
    assert "too few" in fc.check(*record(years=2))["verdict"]
    with pytest.raises(ValueError, match="upstream"):
        fc.check_table(pd.DataFrame(dict(pair=[1], indicator=[1], date=[1], downstream=[1])))


def test_dates_are_day_first_unless_year_first():
    d = fc._dates(["5/02/2020", "2020-02-05", "2020-02-05 09:30:00", "25/12/2019 14:00"])
    assert d.dt.strftime("%Y%m%d").tolist() == ["20200205"] * 3 + ["20191225"]
    assert fc._dates(pd.to_datetime(["2020-02-05 23:00"])).dt.hour[0] == 0


def test_lawa_rows():
    def row(site, ind, day, sym, v):
        return dict(LAWASiteID=site, Indicator=ind, SampleDateTime=day, Censor_Symbol=sym, Value=v)
    df = pd.DataFrame([row("A", "TN", "2020-01-05 09:00", "<", "0.1"), row("B", "TN", "2020-01-05 10:00", None, "0.3"),
                       row("B", "TN", "2020-02-05", "", "0.4"),
                       row("A", "pH", "2020-01-05", "", "7"), row("B", "pH", "2020-01-05", "", "7")])
    r = fc.from_lawa(df, {"plant": ("A", "B")})
    assert len(r) == 1 and r.upstream[0] == "<0.1" and r.downstream[0] == "0.3"


def test_one_pair_a_month():
    x = fc.monthly_pairs(["2020-01-02", "2020-01-16", "2020-02-10"], [1, 2, 3], [1, 2, 3])
    assert x.day.dt.day.tolist() == [16, 10]


def test_command_line(tmp_path, monkeypatch, capsys):
    d, u, w = record(ratio=5)
    samples, out = str(tmp_path / "s.csv"), str(tmp_path / "r.csv")
    pd.DataFrame(dict(pair="plant", indicator="TN", date=d, upstream=u, downstream=w)).to_csv(samples, index=False)
    monkeypatch.setattr("sys.argv", ["fixcheck", samples, "--workers", "1", "--out", out])
    fc.main()
    assert "Yes: removing half would show" in capsys.readouterr().out and len(pd.read_csv(out)) == 1


@pytest.mark.slow
def test_named_fall_is_found_at_least_80_percent_of_the_time():
    """Simulated rivers of known noise: the fall is planned from the before-part, then really tested."""
    t = np.round(np.arange(144) * 30.4375)
    after, n = t >= t[96], 80
    K = cov_matrix(0.8, lag_matrix(t))
    L = np.linalg.cholesky(K / np.mean(np.diag(K)) * .02 + np.eye(144) * .02)
    r, hit = np.random.default_rng(5), []
    for _ in range(n):
        y = L @ r.normal(size=144)
        f = fc.MARGIN * fc.smallest_fall(t[~after], y[~after], t[after], B=199)
        q = fc.step_test(t, y - f * after, t[96], B=199)
        hit.append(q.p_boot < .05 and q.estimate < 0)
    assert np.mean(hit) >= .71                       # 80% less two standard errors
