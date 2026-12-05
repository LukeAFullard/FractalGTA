"""Unit & end-to-end smoke tests for Stage 2.1c paired catchments & high-frequency archives."""

from __future__ import annotations

import datetime as dt_mod
import zipfile
from pathlib import Path

import numpy as np
import pytest

import fgta_stage1 as fg1
from benchmarks import stage2_paired_archives as s2p


def test_diurnal_modulated_covariates_rank_and_midnight_pruning():
    # 7-hourly timestamps over 18 months -> full 6 diurnal + seasonally modulated columns
    t_7h = np.arange(0.0, 540.0, 7.0 / 24.0)
    D_7h = s2p.diurnal_modulated_covariates(t_7h, annual_harmonics=2)
    assert D_7h.shape == (t_7h.size, 6)
    X0 = fg1.build_nuisance_design(t_7h, harmonics=2, covariates=D_7h)
    svals = np.linalg.svd(X0, compute_uv=False)
    assert svals[-1] / svals[0] > 1e-4

    # Midnight-only monthly timestamps -> zero diurnal variation -> safely pruned to 0 columns
    t_mid = np.arange(0.0, 3650.0, 30.0)
    D_mid = s2p.diurnal_modulated_covariates(t_mid, annual_harmonics=2)
    assert D_mid.shape == (t_mid.size, 0)


def test_lawa_parser_censoring_audit_and_pair_discovery():
    start = dt_mod.date(2005, 1, 15)
    dates = [start + dt_mod.timedelta(days=30 * i) for i in range(150)]
    rows = []
    rng = np.random.default_rng(7)
    for i, d in enumerate(dates):
        ds = d.isoformat()
        # Control (Native) site: clean NNN (~4.7% censored) & EC (0% censored)
        rows.append(
            {
                "LawaSiteID": "GW-0001",
                "SiteName": "Hutt River at Kaitoke",
                "Region": "Wellington",
                "Catchment": "Hutt",
                "Landcover": "Native",
                "Lat": -41.06,
                "Long": 175.18,
                "SampleDateTime": ds,
                "Indicator": "Nitrate-Nitrogen",
                "RawValue": "<0.002" if i < 7 else f"{0.05 * np.exp(0.15 * rng.standard_normal()):.4f}",
                "Symbol": "<" if i < 7 else "",
            }
        )
        rows.append(
            {
                "LawaSiteID": "GW-0001",
                "SiteName": "Hutt River at Kaitoke",
                "Region": "Wellington",
                "Catchment": "Hutt",
                "Landcover": "Native",
                "Lat": -41.06,
                "Long": 175.18,
                "SampleDateTime": ds,
                "Indicator": "Electrical Conductivity",
                "RawValue": f"{75.0 * np.exp(0.1 * rng.standard_normal()):.2f}",
                "Symbol": "",
            }
        )
        # Impact (Pasture) site: clean NNN (0% censored), clean EC, heavy-censored DRP (40% -> Stage 3 Tobit)
        rows.append(
            {
                "LawaSiteID": "GW-0002",
                "SiteName": "Hutt River at Boulcott",
                "Region": "Wellington",
                "Catchment": "Hutt",
                "Landcover": "Pasture",
                "Lat": -41.20,
                "Long": 174.91,
                "SampleDateTime": ds,
                "Indicator": "TON",
                "RawValue": f"{0.45 * np.exp(0.2 * rng.standard_normal()):.4f}",
                "Symbol": "",
            }
        )
        rows.append(
            {
                "LawaSiteID": "GW-0002",
                "SiteName": "Hutt River at Boulcott",
                "Region": "Wellington",
                "Catchment": "Hutt",
                "Landcover": "Pasture",
                "Lat": -41.20,
                "Long": 174.91,
                "SampleDateTime": ds,
                "Indicator": "EC",
                "RawValue": f"{120.0 * np.exp(0.12 * rng.standard_normal()):.2f}",
                "Symbol": "",
            }
        )
        rows.append(
            {
                "LawaSiteID": "GW-0002",
                "SiteName": "Hutt River at Boulcott",
                "Region": "Wellington",
                "Catchment": "Hutt",
                "Landcover": "Pasture",
                "Lat": -41.20,
                "Long": 174.91,
                "SampleDateTime": ds,
                "Indicator": "DRP",
                "RawValue": "0.004" if i < 60 else f"{0.012 * np.exp(0.2 * rng.standard_normal()):.4f}",
                "Symbol": "<" if i < 60 else "",
            }
        )

    series_map, audit_rows = s2p.parse_lawa_river_wq_records(rows, max_censored_pct=15.0, min_samples=60)
    assert len(series_map) == 5

    drp_row = next(r for r in audit_rows if r["site_id"] == "GW-0002" and r["indicator"] == "DRP")
    assert drp_row["pct_censored_left"] == pytest.approx(40.0, abs=0.1)
    assert drp_row["stage2_eligible"] is False
    assert drp_row["stage3_tobit_candidate"] is True

    nnn_ctrl = next(r for r in audit_rows if r["site_id"] == "GW-0001" and r["indicator"] == "NNN")
    assert nnn_ctrl["stage2_eligible"] is True
    assert nnn_ctrl["pct_censored_left"] == pytest.approx(700.0 / 150.0, abs=0.2)

    pairs = s2p.discover_lawa_paired_catchments(series_map, audit_rows, min_overlap_yr=8.0, min_n=70)
    pair_types = {p["pair_type"] for p in pairs}
    assert "paired_catchment" in pair_types
    assert "same_site" in pair_types
    assert any(p["pair_type"] == "paired_catchment" and p["target_indicator"] == "NNN" for p in pairs)

    # LAWA State & Trend parser
    trend_rows = s2p.parse_lawa_state_trend_records(
        [
            {
                "LawaSiteID": "GW-0002",
                "Indicator": "Nitrate-Nitrogen",
                "TrendPeriod": "15-year",
                "TrendDirection": "Very likely degrading",
                "TrendScore": 2,
                "AnnualSenSlope": 0.018,
            }
        ]
    )
    assert trend_rows[0]["indicator"] == "NNN"
    assert trend_rows[0]["lawa_sen_slope"] == pytest.approx(0.018)

    # LAWA HTML link scraper converts Google Sheets URLs cleanly
    sample_html = """
    <a href="https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit#gid=0">LAWA River WQ monitoring data North Island 1</a>
    <a href="/media/lawa_river_state_and_trend_2026.csv">River Water Quality State and Trend Results</a>
    """
    links = s2p.scrape_lawa_download_links(sample_html)
    assert len(links) == 2
    assert links[0]["category"] == "river_wq_monitoring"
    assert links[0]["export_url"].endswith("/export?format=xlsx")
    assert links[1]["category"] == "river_state_trend"


def test_hilltop_xml_parsers_and_nrfa_csv():
    sitelist_xml = b"""<?xml version="1.0"?>
    <HilltopServer>
      <Site Name="Hutt River at Kaitoke"><Easting>1784000</Easting><Northing>5452000</Northing></Site>
      <Site Name="Hutt River at Boulcott"><Easting>1760000</Easting><Northing>5436000</Northing></Site>
    </HilltopServer>"""
    sites = s2p.parse_hilltop_sitelist(sitelist_xml)
    assert [s["site_name"] for s in sites] == ["Hutt River at Kaitoke", "Hutt River at Boulcott"]

    mlist_xml = b"""<?xml version="1.0"?>
    <HilltopServer>
      <DataSource Name="Water Quality">
        <From>2004-01-01T00:00:00</From><To>2025-12-31T00:00:00</To>
        <Measurement Name="Nitrate-Nitrogen"><Units>mg/L</Units></Measurement>
        <Measurement Name="Electrical Conductivity"><Units>uS/cm</Units></Measurement>
      </DataSource>
    </HilltopServer>"""
    meas = s2p.parse_hilltop_measurement_list(mlist_xml)
    assert len(meas) == 2
    assert meas[0]["measurement"] == "Nitrate-Nitrogen"

    getdata_xml = b"""<?xml version="1.0"?>
    <Hilltop><Measurement SiteName="Hutt River at Kaitoke">
      <Data>
        <E><T>2020-01-15T10:30:00</T><I1>&lt;0.002</I1></E>
        <E><T>2020-02-15T11:00:00</T><I1>0.045</I1></E>
        <E><T>2020-03-15T09:15:00</T><I1>0.052</I1></E>
      </Data>
    </Measurement></Hilltop>"""
    ts = s2p.parse_hilltop_getdata_xml(getdata_xml)
    assert ts["n_total"] == 3
    assert bool(ts["censored_left"][0]) is True
    assert bool(ts["censored_left"][1]) is False
    assert ts["values"][1] == pytest.approx(0.045)
    assert ts["pct_censored_left"] == pytest.approx(33.33, abs=0.05)

    nrfa_text = (
        "file,timestamp,2026-01-01\n"
        "station,id,54091\n"
        "dataType,id,gdf\n"
        "data,first,1983-01-01\n"
        "1983-01-01,0.142\n"
        "1983-01-02,0.188\n"
        "1983-01-03,-999\n"
        "1983-01-04,0.215\n"
    )
    q_dict = s2p.parse_nrfa_daily_flow_csv(nrfa_text)
    assert q_dict["t_days"].size == 3
    assert q_dict["flow_m3s"][-1] == pytest.approx(0.215)


def test_plynlimon_strict_separation_zip_and_swiss_prealps(tmp_path: Path):
    csv_buf = (
        "Site,Date_Time,Cl,NO3,DOC,pH\n"
        "UHF,01/05/2007 00:00,3.1,0.22,2.5,5.1\n"
        "UHF,01/05/2007 07:00,3.2,-999,2.6,5.2\n"
        "LHF,01/05/2007 00:00,3.4,0.31,2.8,5.4\n"
        "LHF,01/05/2007 07:00,3.5,0.33,2.9,5.5\n"
    )
    zpath = tmp_path / "plynlimon_7h.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("Plynlimon_7hourly.csv", csv_buf)

    with pytest.raises(ValueError, match="archive_kind"):
        s2p.load_plynlimon_archive(zpath, archive_kind="mixed")

    data_7h = s2p.load_plynlimon_archive(zpath, archive_kind="7hourly")
    assert set(data_7h.keys()) == {"Upper Hafren", "Lower Hafren"}
    uhf = data_7h["Upper Hafren"]
    assert np.isclose(uhf["t_days"][1] - uhf["t_days"][0], 7.0 / 24.0)
    assert np.isnan(uhf["analytes"]["NO3"][1])

    swiss_rows = [
        {"Date": "2017-01-01", "Site": "Erlenbach", "Sample_Type": "Streamwater", "Q_mm_d": 2.1, "Ca": 42.0, "NO3": 0.85},
        {"Date": "2017-01-02", "Site": "Erlenbach", "Sample_Type": "Streamwater", "Q_mm_d": 2.5, "Ca": -9999, "NO3": 0.91},
        {"Date": "2017-01-01", "Site": "Vogelbach", "Sample_Type": "Streamwater", "Q_mm_d": 1.9, "Ca": 38.0, "NO3": 0.62},
        {"Date": "2017-01-01", "Site": "Erlenbach", "Sample_Type": "Precipitation", "Q_mm_d": -9999, "Ca": 1.2, "NO3": 0.40},
    ]
    sw = s2p.parse_swiss_prealps_table(swiss_rows)
    assert set(sw.keys()) == {"Erlenbach", "Vogelbach"}
    assert sw["Erlenbach"]["n_rows"] == 2
    assert np.isnan(sw["Erlenbach"]["analytes"]["CA"][1])


def test_stage2_1c_end_to_end_synthetic_hf_vs_lf():
    """Smoke test: synthetic 7-hourly (with seasonal-diurnal cycle) vs weekly transfer comparison."""
    rng = np.random.default_rng(1234)
    n_hf = 110
    t_hf = np.sort(np.linspace(0.0, 620.0, n_hf) + rng.uniform(-0.15, 0.15, size=n_hf))
    q_daily_t = np.arange(-40.0, 650.0, 1.0)
    q_daily = np.exp(0.3 * np.sin(2.0 * np.pi * q_daily_t / 365.25) + 0.2 * rng.standard_normal(q_daily_t.size))

    u_hf = np.cumsum(rng.standard_normal(n_hf)) * 0.06
    diurnal_sig = (0.15 + 0.10 * np.cos(2.0 * np.pi * t_hf / 365.25)) * np.sin(2.0 * np.pi * t_hf)
    r_hf = np.exp(1.2 + u_hf + 0.08 * rng.standard_normal(n_hf))
    y_hf = np.exp(1.5 + 0.95 * u_hf + diurnal_sig + 0.08 * rng.standard_normal(n_hf))

    res_hf = s2p.evaluate_stage2_1c_pair(
        pair_name="Synth_HF_Cl",
        archive="Plynlimon_7h_Synth",
        archive_cadence="7hourly",
        pair_type="paired_catchment",
        target_analyte="CL",
        ref_analyte="CL",
        t_y=t_hf,
        y_raw=y_hf,
        t_r=t_hf,
        r_raw=r_hf,
        t_q_y=q_daily_t,
        q_y=q_daily,
        t_q_r=q_daily_t,
        q_r=q_daily,
        role="shared_forced",
        fit_lag=False,
        include_diurnal=True,
        max_exact_n=110,
        n_surrogates=30,
        run_bayesian=False,
        maxiter=60,
        run_ref_step_guard=False,
        metadata={"site_key": "Hafren"},
    )
    assert res_hf["n_diurnal_cols"] == 6
    assert res_hf["stage2_gamma_hat"] > 0.5
    assert res_hf["r_eff_squared"] > 0.3
    assert res_hf["holdout"]["crps_improvement_pct"] > 5.0

    # Matching synthetic weekly low-frequency archive
    n_lf = 100
    t_lf = np.linspace(0.0, 2000.0, n_lf)
    u_lf = np.cumsum(rng.standard_normal(n_lf)) * 0.08
    r_lf = np.exp(1.2 + u_lf + 0.08 * rng.standard_normal(n_lf))
    y_lf = np.exp(1.5 + 0.90 * u_lf + 0.08 * rng.standard_normal(n_lf))

    res_lf = s2p.evaluate_stage2_1c_pair(
        pair_name="Synth_LF_Cl",
        archive="Plynlimon_Weekly_Synth",
        archive_cadence="weekly",
        pair_type="paired_catchment",
        target_analyte="CL",
        ref_analyte="CL",
        t_y=t_lf,
        y_raw=y_lf,
        t_r=t_lf,
        r_raw=r_lf,
        role="shared_forced",
        fit_lag=False,
        include_diurnal=False,
        max_exact_n=100,
        n_surrogates=30,
        run_bayesian=False,
        maxiter=60,
        run_ref_step_guard=False,
        metadata={"site_key": "Hafren"},
    )
    comp = s2p.compare_highfreq_vs_lowfreq_transfer([res_hf], [res_lf])
    assert len(comp) == 1
    assert comp[0]["transfer_regime"] == "SCALE_CONSISTENT"


def test_short_lag_fit_lag_no_saddle_trap_and_long_plynlimon_parsers():
    """Regression: fit_lag=True on 7-hourly data with ~0.1d lag must NOT stall at (gamma=0, mu_tau=15d)."""
    import fgta_stage2 as fg2

    rng = np.random.default_rng(999)
    n = 110
    t = np.arange(n, dtype=np.float64) * (7.0 / 24.0)
    # Generate strongly coupled 7-hourly pair with true mu_tau = 0.10 d (~2.4 h), gamma = 0.90
    p_true = fg2.PairwiseCovParams(
        beta_c=1.2, alpha_f_c=1.1, rho_r=0.05,
        beta_vy=0.8, alpha_f_vy=1.1, rho_y=0.05,
        lambda_r=1.5, gamma=0.90, mu_tau=0.10, shape_k=2.0,
        tau0=0.073,
    )
    d0 = fg2.build_joint_data(
        t, np.zeros(n), [{"times": t, "values": np.zeros(n), "name": "UHF", "role": "shared_forced", "harmonics": 1}],
        y_harmonics=1,
    )
    Sig0 = fg2.build_pairwise_cov(
        t, t, d0.refs[0].cs, d0.target.cs, p_true,
        coinc_ry=d0.coinc_ry_list[0], lag_cache_r=d0.refs[0].lag_cache, lag_cache_y=d0.target.lag_cache,
    )
    cho = fg2.factorize_joint_cov(Sig0, audit_cond=False)
    z0 = 0.3 * (cho.L @ rng.standard_normal(d0.m_tot))
    r = d0.refs[0].cs.Q @ z0[: d0.m_r_tot]
    y = d0.target.cs.Q @ z0[d0.m_r_tot :]

    d_fit = fg2.build_joint_data(
        t, y, [{"times": t, "values": r, "name": "UHF", "role": "shared_forced", "harmonics": 1}],
        y_harmonics=1,
    )
    cfg = fg2.PairwiseParamConfig(tau0=0.073, fit_lag=True, fit_same_bottle_nugget=False, n_quad=12)
    res = fg2.fit_pairwise_frequentist(d_fit, cfg=cfg, maxiter=80)
    assert res.cov_params_h1.gamma > 0.65, f"Stuck at gamma={res.cov_params_h1.gamma}"
    assert res.cov_params_h1.mu_tau < 1.5, f"Stuck at mu_tau={res.cov_params_h1.mu_tau}"
    assert res.attribution.r_eff_squared > 0.50

    # Long-format Plynlimon CSV + ion-charge / unit headers
    long_rows = [
        {"Site_ID": "UHF", "Sample Date": "01/05/1998", "Determinand": "Cl- (mg/l)", "Value": "3.4"},
        {"Site_ID": "UHF", "Sample Date": "01/05/1998", "Determinand": "Ca2+ mg/l", "Value": "1.2"},
        {"Site_ID": "LHF", "Sample Date": "01/05/1998", "Determinand": "Mg_mg_l-1", "Value": "0.8"},
    ]
    parsed = s2p.parse_plynlimon_table(long_rows, archive_kind="weekly")
    assert "CL" in parsed["Upper Hafren"]["analytes"]
    assert "CA" in parsed["Upper Hafren"]["analytes"]
    assert "MG" in parsed["Lower Hafren"]["analytes"]

    # Hilltop WQSample Parameter format
    wq_xml = b"""<?xml version="1.0"?>
    <Hilltop><Measurement SiteName="Selwyn">
      <Data>
        <E><T>2021-01-10T09:00:00</T><Parameter Name="Value" Value="&lt;0.005"/></E>
        <E><T>2021-02-10T09:00:00</T><Parameter Name="Value" Value="0.42"/></E>
      </Data>
    </Measurement></Hilltop>"""
    ts = s2p.parse_hilltop_getdata_xml(wq_xml)
    assert ts["n_total"] == 2
    assert bool(ts["censored_left"][0]) is True
    assert ts["values"][1] == pytest.approx(0.42)

    # LAWA JSON-embedded Google Sheet URL extraction
    js_html = '{"title":"River WQ North Island 1","url":"https:\\/\\/docs.google.com\\/spreadsheets\\/d\\/9ZzYyXxWwVvUuTtSsRrQqPp\\/edit"}'
    lk = s2p.scrape_lawa_download_links(js_html)
    assert len(lk) == 1
    assert lk[0]["export_url"] == "https://docs.google.com/spreadsheets/d/9ZzYyXxWwVvUuTtSsRrQqPp/export?format=xlsx"

