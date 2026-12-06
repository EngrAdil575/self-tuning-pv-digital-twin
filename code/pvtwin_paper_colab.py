"""
=====================================================================================================================
 Self-tuning physics-informed digital twin for photovoltaic power prediction under sensor faults
 Anonymous Authors  -  complete Python code of the paper in ONE file
=====================================================================================================================

HOW TO RUN IN GOOGLE COLAB
  1. Upload this file (pvtwin_paper_colab.py) and pvtwin_results.zip in the Colab file panel (folder icon, left).
  2. In a code cell, run:        %run pvtwin_paper_colab.py
  3. After about 5 minutes paper_outputs.zip (all figures and tables of the paper) is ready in the file panel.

  Complete rerun of every experiment from the data (about 3.5 h): upload pvtwin_datasets.zip instead and run
                                 %run pvtwin_paper_colab.py full

WHAT IS IN THIS FILE
  Part 1  settings
  Part 2  the pipeline: writes the code files, installs the packages, runs the experiments in order, builds the
          figures and tables and collects them in paper_outputs.zip
  Part 3  the code of the paper: every script, in plain text (pvtwin/pvtwin.py is the core library of the twin;
          the other files are the experiments, the figures and the tables; journal/ holds the LaTeX sources)
=====================================================================================================================
"""
# ------------------------------------------------------------------ Part 1: settings
import os, sys, io, time, json, shutil, zipfile, subprocess, glob
_args = [a for a in sys.argv[1:] if not a.startswith("-")]
MODE = _args[0] if _args else "results"          # "results" or "full"
RESULTS_ZIP = "pvtwin_results.zip"                # used when MODE == "results"
DATA_ZIP = "pvtwin_datasets.zip"                  # used when MODE == "full"
WORKDIR = "pvtwin_paper"                          # the code is written into this folder
INSTALL = True                                    # install the package versions used for the paper
BUILD_PDF = False                                 # True: also compile main.pdf and supplementary.pdf (installs LaTeX)
DOWNLOAD = False                                  # True: download paper_outputs.zip at the end (Colab)
PINS = ['numpy==2.5.3', 'pandas==3.0.5', 'scipy==1.18.1', 'scikit-learn==1.9.1', 'lightgbm==4.7.0', 'xgboost==3.4.1', 'catboost==1.2.10', 'pvlib==0.16.1', 'matplotlib==3.11.2', 'openpyxl', 'pymupdf', 'openpyxl', 'pymupdf']

def log(msg): print(time.strftime("%H:%M:%S"), msg, flush=True)

# ------------------------------------------------------------------ Part 2: the pipeline
def find(name):
    """Looks for the zip in the working folder, /content and Google Drive, also under names such as
    'pvtwin_results (1).zip' that a second upload or download gives. In Colab it opens an upload dialog if nothing is found."""
    stem = os.path.splitext(os.path.basename(name))[0]
    for d in (".", "/content", "/content/drive/MyDrive", ".."):
        if os.path.exists(os.path.join(d, name)): return os.path.abspath(os.path.join(d, name))
        hits = sorted(glob.glob(os.path.join(d, glob.escape(stem) + "*.zip")), key=os.path.getmtime)
        if hits: return os.path.abspath(hits[-1])
    try:
        from google.colab import files
        print(f"{name} was not found. Choose it in the upload dialog below (it may take a few minutes for a large file).")
        up = files.upload()
        for k in up:
            if k.lower().endswith(".zip"): return os.path.abspath(k)
    except ImportError:
        pass
    return None

def unzip_into(path, dest, strip_top=None):
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            name = m.filename
            if strip_top and name.startswith(strip_top + "/"): name = name[len(strip_top) + 1:]
            if not name or name.endswith("/"): continue
            out = os.path.join(dest, name); os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(m) as src, open(out, "wb") as dst: shutil.copyfileobj(src, dst)

def main():
    global W, HOME
    # ------------------------------------------------------------------ 1. code

    HOME = os.getcwd(); W = os.path.abspath(WORKDIR); os.makedirs(W, exist_ok=True)
    for path, text in FILES.items():                      # write the code of the paper (listed at the end of this file)
        full = os.path.join(W, path); os.makedirs(os.path.dirname(full), exist_ok=True)
        open(full, "w").write(text.lstrip("\n"))
    log(f"{len(FILES)} code files written to {W}")

    # ------------------------------------------------------------------ 2. packages
    PINS = ["numpy==2.5.3", "pandas==3.0.5", "scipy==1.18.1", "scikit-learn==1.9.1", "lightgbm==4.7.0", "xgboost==3.4.1",
            "catboost==1.2.10", "pvlib==0.16.1", "matplotlib==3.11.2", "openpyxl", "pymupdf"]
    if INSTALL:
        log("installing packages (the experiments run in separate processes, so no restart is needed)")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PINS)
        if r.returncode:   # an older Python may not have every pinned version: fall back to recent versions
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "pandas>=2.2", "scipy", "scikit-learn", "lightgbm",
                            "xgboost", "catboost", "pvlib>=0.11", "matplotlib", "openpyxl", "pymupdf"])
        if MODE == "full":
            subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode and \
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
    os.chdir(W)
    vers = subprocess.run([sys.executable, "-c", "import sys, numpy, pandas, sklearn, matplotlib; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__, '| matplotlib', matplotlib.__version__)"], capture_output=True, text=True).stdout.strip()
    log("versions: " + vers)
    os.makedirs("logs", exist_ok=True); os.makedirs("paper_out/generic", exist_ok=True); os.makedirs("paper_out/multiyear", exist_ok=True)
    os.makedirs("paper_out/pakistan", exist_ok=True); os.makedirs("journal/figures", exist_ok=True)

    # ------------------------------------------------------------------ 3. inputs
    if MODE == "results":
        z = find(RESULTS_ZIP)
        if not z: raise SystemExit(f"{RESULTS_ZIP} not found: upload it to the Colab file panel (left side, folder icon) and run the cell again")
        unzip_into(z, W, strip_top="pvtwin_results"); log("result files unpacked")
    elif MODE == "full":
        z = find(DATA_ZIP)
        if not z: raise SystemExit(f"{DATA_ZIP} not found: upload it to the Colab file panel (left side, folder icon) and run the cell again")
        if not os.path.exists("data/raw"): unzip_into(z, W, strip_top="pvtwin_data"); log("datasets unpacked")
        for y in (2024, 2025):     # the 2024-2026 folder shares the 2024 and 2025 files with the multi-year folder
            if not os.path.exists(f"data/dkasc26/Alice_Springs_{y}.csv"): shutil.copy(f"data/dkasc_all/Alice_Springs_{y}.csv", f"data/dkasc26/")
    else:
        raise SystemExit('MODE must be "results" or "full"')

    # ------------------------------------------------------------------ 4. steps
    G, MY = "paper_out/generic", "paper_out/multiyear"
    PY = sys.executable
    def S(name, cmd, out, env=None, minutes=1):
        return dict(name=name, cmd=cmd, out=out, env=env or {}, minutes=minutes)

    def recal():          # recalibration rule selected on validation (written by select_robust_v11.py)
        try: return json.load(open(f"{G}/robust_v3_selected.json"))["DKASC"]
        except Exception: return "persist 5%/28 d"

    EXPERIMENTS = [
        S("online weather: Open-Meteo archive", [PY, "pvtwin/openmeteo_prep.py", "data/raw/open-meteo-23.80S133.86E558m.csv", "data/raw/open-meteo-22.39N114.22E151m.csv"], f"{G}/openmeteo_hkust.pkl", {"DKASC_DIR": "data/dkasc26"}, 3),
        S("online weather: NASA POWER", [PY, "pvtwin/nasa_prep.py", "data/raw/POWER_Point_Hourly_20240101_20251231_023d76S_133d88E_UTC.csv", "data/raw/POWER_Point_Hourly_20210501_20231231_022d34N_114d26E_UTC.csv"], f"{G}/nasa_hkust.pkl", {"DKASC_DIR": "data/dkasc26"}, 3),
        S("three-site accuracy, on-site weather", [PY, "pvtwin/experiment_cross3.py"], f"{G}/cross3_accuracy_onsite.csv", {"WEATHER_SOURCE": "onsite", "DKASC_DIR": "data/dkasc26"}, 3),
        S("three-site accuracy, Open-Meteo", [PY, "pvtwin/experiment_cross3.py"], f"{G}/cross3_accuracy_openmeteo.csv", {"WEATHER_SOURCE": "openmeteo", "DKASC_DIR": "data/dkasc26"}, 2),
        S("three-site accuracy, NASA POWER", [PY, "pvtwin/experiment_cross3.py"], f"{G}/cross3_accuracy_nasa.csv", {"WEATHER_SOURCE": "nasa", "DKASC_DIR": "data/dkasc26"}, 2),
        S("daily and monthly accuracy (on-site)", [PY, "pvtwin/daily_metrics.py", "onsite"], f"{G}/daily_accuracy_onsite.csv"),
        S("daily and monthly accuracy (Open-Meteo)", [PY, "pvtwin/daily_metrics.py", "openmeteo"], f"{G}/daily_accuracy_openmeteo.csv"),
        S("daily and monthly accuracy (NASA POWER)", [PY, "pvtwin/daily_metrics.py", "nasa"], f"{G}/daily_accuracy_nasa.csv"),
        S("system table", [PY, "pvtwin/build_sys.py"], f"{G}/sys_onsite.pkl", {"WEATHER_SOURCE": "onsite", "DKASC_DIR": "data/dkasc26"}, 1),
        S("system table with weather frames", [PY, "pvtwin/build_sys_w.py"], f"{G}/sys_w_onsite.pkl", {"WEATHER_SOURCE": "onsite", "DKASC_DIR": "data/dkasc26"}, 1),
        S("learning curve and transfer (Fig. 2a)", [PY, "pvtwin/robustness.py"], f"{G}/robust_accuracy.csv", {}, 5),
        S("test scores of every learner", [PY, "pvtwin/estimation_models.py"], f"{G}/estimation_models.csv", {}, 18),
        S("static stacked ensemble", [PY, "pvtwin/estimation_final.py"], f"{G}/estimation_final_pred.pkl", {}, 16),
        S("forward-chained validation fold (Table 5)", [PY, "pvtwin/estimation_v10b.py"], f"{G}/estimation_v10val_all_pred.pkl", {"TAG": "all"}, 7),
        S("merge validation and test scores", [PY, "pvtwin/estimation_v10_merge.py"], f"{G}/estimation_v10.csv"),
        S("main model: self-tuned Extra Trees (Table 4)", [PY, "pvtwin/et_main_v10.py"], f"{G}/estimation_v10_main.csv", {}, 2),
        S("prediction intervals (Table 7, Fig. 4)", [PY, "pvtwin/intervals_v10.py"], f"{G}/intervals_v10_cond.csv", {}, 4),
        S("power alerts (Supp. Table S13)", [PY, "pvtwin/alerts_v10.py"], f"{G}/alerts_v10.csv", {}, 10),
        S("sensor faults and noise (Table 8, Fig. 5)", [PY, "pvtwin/robust_v3c.py"], f"{G}/robust_v3_et11.csv", {"MAIN": "et", "TAG": "et11"}, 31),
        S("select the recalibration rule on validation", [PY, "pvtwin/select_robust_v11.py"], f"{G}/robust_v3_selected.json", {"TAG": "et11"}),
        S("DKASC eleven-year history", [PY, "dkasc_multiyear.py"], f"{MY}/pi_daily.pkl", {}, 2),
        S("DKASC history with online weather", [PY, "dkasc_multiyear_online.py"], f"{MY}/sensor_vs_online_yearly.csv", {}, 1),
        S("DKASC hourly table 2015-2025", [PY, "pvtwin/backtest_dkasc.py"], f"{MY}/dkasc_hourly_2015_2025.pkl", {}, 10),
        S("rolling backtest and locked 2026 test (Table 6)", [PY, "pvtwin/backtest_v10.py"], f"{MY}/backtest_v10.csv", {"MAIN": "et", "CAND": "@recal"}, 3),
        S("degradation and RUL (Supp. Fig. S1)", [PY, "rul_multiyear.py"], f"{MY}/rul_multiyear.csv", {}, 5),
        S("degradation estimator on injected losses (Supp. Table S10)", [PY, "pvtwin/plr_synthetic_v10.py"], f"{MY}/plr_synthetic_v10.csv", {}, 2),
        S("forecasts from measurements, three sites (Table 9)", [PY, "pvtwin/forecast_v11.py"], f"{G}/forecast_v11.csv", {}, 33),
        S("forecasts with NWP, DKASC (Table 9)", [PY, "pvtwin/forecast_v11.py"], f"{G}/forecast_v11_nwp_pred.pkl", {"NWP": "1", "SITES": "DKASC"}, 4),
        S("physics-informed transformer with NWP", [PY, "pvtwin/forecast_dl11.py"], f"{G}/forecast_dl11_nwp_pred.pkl", {"NWP": "1", "SITES": "DKASC"}, 10),
        S("baseline predictions for the Diebold-Mariano tests", [PY, "pvtwin/dm_nowcast_v11.py"], f"{G}/dm_nowcast_v11_pred.pkl", {}, 3),
        S("Diebold-Mariano tests (Figs. 3 and 6)", [PY, "pvtwin/dm_tests_v11.py"], f"{G}/dm_v11.csv", {}, 2),
        S("sequence models on 25 systems", [PY, "pvtwin/dl_v2.py"], f"{G}/dl_v2.csv", {}, 45),
        S("cold start and metadata errors (Supp. Table S4)", [PY, "pvtwin/metadata_v10.py"], f"{G}/metadata_v10.csv", {}, 2),
        S("exclusion manifest (Supp. Table S2)", [PY, "pvtwin/exclusion_v10.py"], f"{G}/exclusion_manifest.csv", {}, 1),
        S("twin without on-site sensor (Table 10)", [PY, "pvtwin/sensorfree_v10.py"], f"{G}/sensorfree_v10.csv", {}, 1),
        S("online weather at nine ESMAP stations", [PY, "pvtwin/pakistan_all.py"], "paper_out/pakistan/Karachi_online_vs_ground.csv", {}, 10),
        S("yield bias at the stations", [PY, "pvtwin/econ_pakistan.py"], "paper_out/pakistan/economics.csv", {}, 10),
        S("semi-synthetic test (Supp. Table S12)", [PY, "pvtwin/pakistan_synth2.py"], "paper_out/pakistan/semisynthetic_realistic.csv", {}, 15),
        S("bootstrap intervals and Wilcoxon tests (Supp. Table S14)", [PY, "pvtwin/stats_v10.py"], f"{G}/stats_v10.csv", {}, 1),
    ]
    FIGURES_TABLES = [
        S("Figs. 2, 4, 5", [PY, "make_figs_v10.py", "accuracy", "robust", "intervals"], None),
        S("Figs. 3, 6, 7", [PY, "make_figs_v11.py", "dmn", "dmf", "overlay"], None),
        S("Fig. 8", [PY, "make_figs_v11.py", "day"], None, {"ARR": "A4", "DAY": "2025-12-10", "OUTF": "fig_day"}),
        S("Supp. Fig. S1", [PY, "rul_multiyear.py"], None),
        S("Supp. Fig. S2", [PY, "make_fig_pakistan.py"], None),
        S("tables of the paper", [PY, "gen_tables_v10.py"], None),
        S("supplement", [PY, "make_supp_v10.py"], None),
        S("manuscript", [PY, "build_main_v10.py"], None),
    ]

    def run(step):
        if step["out"] and os.path.exists(step["out"]):
            log(f"skip (done): {step['name']}"); return
        env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg", PYTHONPATH=W + os.pathsep + os.environ.get("PYTHONPATH", ""), **step["env"])
        if env.get("CAND") == "@recal": env["CAND"] = recal()
        log(f"run: {step['name']}  (about {step['minutes']} min)")
        t0 = time.time(); lf = f"logs/{len(os.listdir('logs')):02d}_{step['name'][:40].replace(' ', '_').replace('/', '-')}.log"
        with open(lf, "w") as fh:
            r = subprocess.run(step["cmd"], env=env, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode or (step["out"] and not os.path.exists(step["out"])):
            print(open(lf).read()[-3000:]); raise SystemExit(f"step failed: {step['name']} (log: {W}/{lf})")
        log(f"   done in {(time.time() - t0) / 60:.1f} min")

    if MODE == "full":
        total = sum(s["minutes"] for s in EXPERIMENTS if not (s["out"] and os.path.exists(s["out"])))
        log(f"running the experiments: about {total / 60:.1f} h left on 2 CPU cores")
        for s in EXPERIMENTS: run(s)
    for s in FIGURES_TABLES: run(s)

    # ------------------------------------------------------------------ 5. optional PDF
    if BUILD_PDF:
        if not shutil.which("pdflatex"):
            log("installing LaTeX"); subprocess.run("apt-get -qq install -y texlive-latex-extra texlive-science texlive-fonts-recommended texlive-publishers > /dev/null", shell=True)
        for tex in ("main", "supplementary"):
            for k in range(3):
                subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{tex}.tex"], cwd="journal", capture_output=True)
                if tex == "main" and k == 0: subprocess.run(["bibtex", "main"], cwd="journal", capture_output=True)
        log("PDFs: " + ", ".join(f for f in ("journal/main.pdf", "journal/supplementary.pdf") if os.path.exists(f)))

    # ------------------------------------------------------------------ 6. collect and download
    run(S("collect figures and tables", [PY, "export_outputs.py"], None))
    out = os.path.join(HOME, "paper_outputs.zip"); shutil.copy("paper_outputs.zip", out); os.chdir(HOME)
    log(f"finished: {out}")
    if DOWNLOAD:
        try:
            from google.colab import files; files.download(out)
        except Exception:
            print("download it from:", out)



# ------------------------------------------------------------------ Part 3: the code of the paper (plain text)
FILES = {}

# ====================================================================================================
# brpv_work/brpv_build.py
# ====================================================================================================
FILES['brpv_work/brpv_build.py'] = r'''
"""Build an hourly, quality-audited BR-PVGen table (plant power + plant weather station).
usage: python3 -I brpv_build.py <met dir> <inverter dir> <metadata.csv> <out dir>"""
import sys, os, json
import numpy as np, pandas as pd

met_dir, inv_dir, meta_csv, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
meta = pd.read_csv(meta_csv)
W, P, rows = {}, {}, []
for _, r in meta.iterrows():
    pid = r["id"]; cap_w = float(r["nominal_power_mw"]) * 1e6
    m = pd.read_csv(os.path.join(met_dir, f"{pid}.csv"),
                    usecols=["datetime", "ghi_irradiance_wm2", "poa_irradiance_wm2", "ambient_temperature_celsius",
                             "panel_temperature_celsius", "wind_speed_ms", "interpolated_keys_ghi_irradiance_wm2"], dtype=str, low_memory=False)
    m["datetime"] = pd.to_datetime(m["datetime"], utc=True)
    for c in ["ghi_irradiance_wm2", "poa_irradiance_wm2", "ambient_temperature_celsius", "panel_temperature_celsius", "wind_speed_ms"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m = m.set_index("datetime").sort_index()
    m = m[~m.index.duplicated()]
    w = m.rename(columns={"ghi_irradiance_wm2": "ghi", "poa_irradiance_wm2": "poa", "ambient_temperature_celsius": "temp",
                          "panel_temperature_celsius": "tpanel", "wind_speed_ms": "wind"})[["ghi", "poa", "temp", "tpanel", "wind"]]
    a = dict(id=pid, state=r["brazil_federative_unit"], structure=r["structure_type"], mw=r["nominal_power_mw"],
             ghi_missing_pct=float(w.ghi.isna().mean() * 100), poa_missing_pct=float(w.poa.isna().mean() * 100),
             ghi_max=float(w.ghi.max()), poa_max=float(w.poa.max()), ghi_interpolated_pct=float(m["interpolated_keys_ghi_irradiance_wm2"].notna().mean() * 100))
    for c, lo, hi in [("ghi", -20, 1500), ("poa", -20, 1600), ("temp", -5, 50), ("tpanel", -5, 90), ("wind", 0, 60)]:
        w.loc[~w[c].between(lo, hi), c] = np.nan
    w[["ghi", "poa"]] = w[["ghi", "poa"]].clip(lower=0)
    inv = pd.read_csv(os.path.join(inv_dir, f"{pid}.csv"), usecols=["datetime", "inverter_id", "total_active_power_w"], dtype=str, low_memory=False)
    inv["total_active_power_w"] = pd.to_numeric(inv["total_active_power_w"], errors="coerce")
    inv["datetime"] = pd.to_datetime(inv["datetime"], utc=True)
    n_inv = inv.inverter_id.nunique()
    piv = inv.pivot_table(index="datetime", columns="inverter_id", values="total_active_power_w", aggfunc="mean")
    rep = piv.notna().sum(axis=1)
    complete = rep >= 0.9 * n_inv                          # at least 90% of inverters reporting
    p = (piv.clip(lower=0).sum(axis=1, min_count=1) * n_inv / rep.where(rep > 0)).where(complete) / cap_w
    a.update(n_inverters=int(n_inv), inverter_complete_pct=float(complete.mean() * 100), p_max=float(p.max()))
    a["spikes"] = int((p > 1.2).sum()); p = p.where(p <= 1.2)
    # hourly means with at least 3 of 4 quarter-hours
    wh = w.resample("1h").mean().where(w.ghi.resample("1h").count() >= 3)
    ph = p.resample("1h").mean().where(p.resample("1h").count() >= 3)
    day = wh.ghi > 400
    a["outage_hours"] = int(((ph < 0.02) & day).sum()); ph = ph.where(~((ph < 0.02) & day))
    # label check: correlation of hourly power with GHI at lags -1, 0, +1 h
    a["corr_lag"] = {k: float(ph.corr(wh.ghi.shift(k))) for k in (-1, 0, 1)}
    a["corr_ghi"] = a["corr_lag"][0]; a["corr_poa"] = float(ph.corr(wh.poa))
    a["valid_hours"] = int(ph.notna().sum())
    W[pid] = wh; P[pid] = ph; rows.append(a)
    print(pid, r["structure_type"], f"inv={n_inv}", f"complete={a['inverter_complete_pct']:.1f}%", f"corr={a['corr_ghi']:.3f}",
          f"lags={ {k: round(v, 3) for k, v in a['corr_lag'].items()} }", flush=True)
aud = pd.DataFrame(rows)
aud.drop(columns=["corr_lag"]).to_csv(os.path.join(out, "plant_audit.csv"), index=False)
pd.to_pickle({"W": W, "P": P}, os.path.join(out, "brpv_hourly.pkl"))
print(aud.drop(columns=["corr_lag", "id", "state", "structure"]).describe().round(3).to_string())
'''

# ====================================================================================================
# brpv_work/inverter_events.py
# ====================================================================================================
FILES['brpv_work/inverter_events.py'] = r'''
"""Real fault labels for BR-PVGen from inverter-level data: an inverter that reports (near) zero power while its
peers in the same plant produce is a real inverter outage. The labels are independent of the plant-level detector,
which sees only the plant total and weather.
usage: python3 -I inverter_events.py <inverter dir> <plant_audit.csv> <out dir>"""
import sys, os
import numpy as np, pandas as pd
inv_dir, audit_csv, out = sys.argv[1:4]
aud = pd.read_csv(audit_csv)
aud = aud[(aud.corr_ghi >= 0.85) & (aud.valid_hours >= 3000)]
H, rows = {}, []
for pid in aud.id:
    inv = pd.read_csv(os.path.join(inv_dir, f"{pid}.csv"), usecols=["datetime", "inverter_id", "total_active_power_w"], dtype=str)
    inv["p"] = pd.to_numeric(inv["total_active_power_w"], errors="coerce"); inv["datetime"] = pd.to_datetime(inv["datetime"], utc=True)
    piv = inv.pivot_table(index="datetime", columns="inverter_id", values="p", aggfunc="mean").clip(lower=0)
    if piv.shape[1] < 2: continue
    cap = piv.quantile(0.995)
    n = piv / cap
    med = n.median(axis=1)
    active = med > 0.2                                     # peers clearly producing
    down = (n < 0.05) & piv.notna() & active.values[:, None]
    under = (n < 0.7 * med.values[:, None]) & ~down & piv.notna() & active.values[:, None]
    rep_cap = (piv.notna() * cap).sum(axis=1)
    loss_down = (down * cap).sum(axis=1) / rep_cap.where(rep_cap > 0)          # plant fraction lost to outages
    loss_under = ((med.values[:, None] - n).clip(lower=0) * cap * under).sum(axis=1) / (rep_cap * med).where(rep_cap > 0)
    q = pd.DataFrame({"loss_down": loss_down.where(active), "loss_under": loss_under.where(active),
                      "n_down": down.sum(axis=1).where(active), "active": active})
    h = q.resample("1h").agg({"loss_down": "mean", "loss_under": "mean", "n_down": "max", "active": "sum"})
    h.index = h.index + pd.Timedelta(minutes=30)
    H[pid] = h
    rows.append(dict(id=pid, inverters=piv.shape[1], active_qh=int(active.sum()), down_qh=int((loss_down > 0).sum()),
                     down_hours=int((h.loss_down >= 0.01).sum()), under_hours=int((h.loss_under >= 0.05).sum())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(out, "inverter_event_summary.csv"), index=False)
pd.to_pickle(H, os.path.join(out, "inverter_events_hourly.pkl"))
'''

# ====================================================================================================
# build_main_v10.py
# ====================================================================================================
FILES['build_main_v10.py'] = r'''
"""Assembles journal/main.tex (v10) from the section files and the generated tables."""
import os, re
J = "journal"
pre = open(f"{J}/main_v9_cas.tex").read().split(r"\shorttitle")[0]
pre = "\n".join(l for l in pre.split("\n") if not l.lstrip().startswith("%"))
# print the ORCID line only when \orcidauthor entries exist
pre += "\\ExplSyntaxOn\n\\cs_set_eq:NN \\__orig_printorcid: \\printorcid\n\\RenewDocumentCommand \\printorcid { } { \\seq_if_empty:NF \\g_stm_orcid_seq { \\__orig_printorcid: } }\n\\ExplSyntaxOff\n"

body = open(f"{J}/body_front.tex").read()
for k in ["ABSTRACT", "HIGHLIGHTS"]:
    f = f"{J}/{k.lower()}.tex"
    if os.path.exists(f): body = body.replace(k, open(f).read().strip())
txt = pre + body + "\n" + open(f"{J}/sec12.tex").read() + "\n" + open(f"{J}/sec34.tex").read() + "\n" + open(f"{J}/sec5.tex").read() + "\n" + open(f"{J}/sec67.tex").read() + "\n" + open(f"{J}/end_matter.tex").read()
for tok in re.findall(r"\bTEXT[A-Z]+\b", txt):
    f = f"{J}/{tok.lower()}.tex"; txt = txt.replace(tok, open(f).read().strip() if os.path.exists(f) else r"\tbd{[" + tok + "]}")
for tok, fn in [("TABMAIN", "tab_main"), ("TABMODELS", "tab_models"), ("TABBACKTEST", "tab_backtest"), ("TABINTERVALS", "tab_intervals"), ("TABROBUST", "tab_robust"), ("TABSENSORFREE", "tab_sensorfree"), ("TABALERTS", "tab_alerts")]:
    f = f"{J}/{fn}.tex"; txt = txt.replace(tok, open(f).read() if os.path.exists(f) else r"\tbd{[" + fn + "]}")
open(f"{J}/main.tex", "w").write(txt); print("main.tex", len(txt), "chars; tbd left:", txt.count(r"\tbd{"))
'''

# ====================================================================================================
# dkasc_multiyear.py
# ====================================================================================================
FILES['dkasc_multiyear.py'] = r'''
"""Multi-year (2015-2025, 2023 missing) performance-loss rate of the five DKASC arrays.
Expected power from (a) the physics core alone and (b) the hybrid model trained on 2015 (out-of-fold within 2015),
both driven only by GHI and air temperature; year-on-year PLR over all day pairs with a 20-day block bootstrap.
Also tracks the weather-station sensors over the decade (clear-day GHI / clear-sky GHI, GTI / GHI)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, "pvtwin")
from pvtwin import Site, physics_features, GEN_FEATS
t0 = time.time(); D = "data/dkasc_all"; OUT = "paper_out/multiyear"; os.makedirs(OUT, exist_ok=True)
TZ = "Australia/Darwin"; W = "101_DKA_WeatherStation_"
ARR = {"A1": ("78_DKA_M11_3_Phase_Active_Power", 26.52, "mono-Si", "dual", 2010), "A2": ("93_DKA_M4_A_Phase_Active_Power", 6.00, "a-Si", "fixed", 2008),
       "A3": ("61_DKA_M15_A_Phase_Active_Power", 5.40, "CdTe", "fixed", 2010), "A4": ("63_DKA_M17_A_Phase_Active_Power", 5.28, "poly-Si", "fixed", 2012),
       "A5": ("213_DKA_M16_A_Phase_II_Active_Power", 6.05, "poly-Si", "fixed", 2016)}
cols = ["timestamp", W + "Global_Horizontal_Radiation", W + "Radiation_Global_Tilted", W + "Weather_Temperature_Celsius"] + [v[0] for v in ARR.values()]
parts = []
for y in [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]:
    d = pd.read_csv(f"{D}/Alice_Springs_{y}.csv", usecols=cols, dtype=str)
    d["timestamp"] = pd.to_datetime(d.timestamp, errors="coerce").dt.round("5min")
    for c in cols[1:]: d[c] = pd.to_numeric(d[c], errors="coerce")
    parts.append(d[d.timestamp.dt.year == y]); print(y, len(parts[-1]), round(time.time() - t0), "s", flush=True)
df = pd.concat(parts).groupby("timestamp").mean().sort_index()
df.index = df.index.tz_localize(TZ)
g, gt, ta = df[W + "Global_Horizontal_Radiation"], df[W + "Radiation_Global_Tilted"], df[W + "Weather_Temperature_Celsius"]
g = g.where(g.between(0, 1400)); gt = gt.where(gt.between(0, 1400)); ta = ta.where(ta.between(-10, 55))
w = pd.DataFrame({"ghi": g, "temp": ta})
rows, pis, sens = [], {}, None
def stuck(s, n=12):
    r = (s.diff() != 0).cumsum(); return s.groupby(r).transform("size").ge(n) & (s > 0)
def blk(r, L=20, B=3000, seed=42):
    gg = np.random.default_rng(seed); v = r.values; n = len(v); nb = int(np.ceil(n / L))
    return np.array([np.median(v[((gg.integers(0, n, nb)[:, None] + np.arange(L)) % n).ravel()[:n]]) for _ in range(B)])
def yoy(pi):
    s = pi.copy(); s.index = s.index.tz_localize(None).normalize()
    prev = s.copy(); prev.index = prev.index + pd.Timedelta(days=365)
    j = pd.concat([s.rename("a"), prev.rename("b")], axis=1).dropna(); r = (j.a / j.b - 1) * 100
    return r[r.between(r.quantile(.02), r.quantile(.98))].sort_index()
for lab, (col, kwp, tech, trk, inst) in ARR.items():
    site = Site(lab, -23.762, 133.875, TZ, kwp, tech, tilt=20, azimuth=0, tracking=trk)
    F = physics_features(w, site)
    y = (df[col] / kwp).clip(lower=0); p999 = y[F.zenith < 85].quantile(0.999); y = y.where(y <= 1.3 * p999)
    y = y.where(~((g > 300) & (y < 0.02))); y = y.where(~stuck(y))
    ok = (F.zenith < 85) & y.notna() & F.y_phys.notna() & F.temp.notna()
    # (b) hybrid trained on 2015, out-of-fold in 2015
    yr = F.index.year; wk = F.index.isocalendar().week.to_numpy() % 4
    cnt = pd.Series(ok.values, index=F.index).groupby(yr).sum(); y0 = int(cnt[cnt > 20000].index.min())
    tr = ok & (yr == y0); exp = pd.Series(np.nan, index=F.index)
    P = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
    for f in range(4):
        m = lgb.LGBMRegressor(**P).fit(F.loc[tr & (wk != f), GEN_FEATS], (y - F.y_phys)[tr & (wk != f)]); s = tr & (wk == f)
        exp[s] = F.y_phys[s] + m.predict(F.loc[s, GEN_FEATS])
    m = lgb.LGBMRegressor(**P).fit(F.loc[tr, GEN_FEATS], (y - F.y_phys)[tr]); s = ok & (yr > y0)
    exp[s] = F.y_phys[s] + m.predict(F.loc[s, GEN_FEATS])
    good = ok & (F.kt > 0.6) & (F.zenith < 70)
    for meth, e in [("Physics only", F.y_phys), ("Hybrid (trained first year)", exp)]:
        a, b, n = y[good].resample("D").sum(), e[good].resample("D").sum(), y[good].resample("D").count()
        pi = (a / b).where((n >= 40) & (b > 0)).dropna(); pis[(lab, meth)] = pi
        r = yoy(pi); bb = blk(r)
        ann = pi[pi.index.year >= y0].groupby(pi[pi.index.year >= y0].index.year).median()
        trend = np.polyfit(ann.index.values, ann.values / ann.values[0] * 100, 1)[0]
        rows.append(dict(array=lab, tech=tech, installed=inst, method=meth, PLR_yoy=float(r.median()), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)),
                         pairs=len(r), PLR_annual_trend=float(trend), years=int(ann.size), first_year=y0))
    print(lab, round(time.time() - t0), "s", flush=True)
# sensor history: clear days (daily GHI / clear-sky GHI > 0.9), median GTI/GHI and GHI/clear-sky per year
from pvlib.location import Location
cs = Location(-23.762, 133.875, tz=TZ).get_clearsky(df.index, model="ineichen")["ghi"]
z = physics_features(w, Site("x", -23.762, 133.875, TZ, 1)).zenith
m = z < 60; dd = pd.DataFrame({"g": g[m], "gti": gt[m], "cs": cs[m]}).dropna().resample("D").sum(); dd = dd[(dd.cs > 0)]
dd = dd[dd.g / dd.cs > 0.9]
sens = pd.DataFrame({"GTI_over_GHI": (dd.gti / dd.g).groupby(dd.index.year).median(), "GHI_over_clearsky": (dd.g / dd.cs).groupby(dd.index.year).median(), "clear_days": dd.g.groupby(dd.index.year).size()})
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/plr_multiyear.csv", index=False); sens.to_csv(f"{OUT}/sensor_history.csv")
pd.to_pickle(pis, f"{OUT}/pi_daily.pkl")
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False)); print(sens.round(4).to_string())
print("annual PI (hybrid):"); print(pd.DataFrame({lab: pis[(lab, "Hybrid (trained first year)")].groupby(pis[(lab, "Hybrid (trained first year)")].index.year).median() for lab in ARR}).round(3).to_string())
'''

# ====================================================================================================
# dkasc_multiyear_online.py
# ====================================================================================================
FILES['dkasc_multiyear_online.py'] = r'''
"""Sensor-independent multi-year PLR for DKASC (2015-2025, no 2023): hourly hybrid model driven by Open-Meteo or NASA POWER
weather only; plus the yearly ratio of the on-site GHI pyranometer to both online sources (sensor-drift check)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, "pvtwin")
from pvtwin import Site, physics_features, GEN_FEATS, OpenMeteoAdapter
src = open("dkasc_multiyear.py").read(); head = src[:src.index("w = pd.DataFrame")]
exec(compile(head, "mh", "exec"))
def stuck(s, n=12):
    r = (s.diff() != 0).cumsum(); return s.groupby(r).transform("size").ge(n) & (s > 0)
def blk(r, L=20, B=3000, seed=42):
    gg = np.random.default_rng(seed); v = r.values; n = len(v); nb = int(np.ceil(n / L))
    return np.array([np.median(v[((gg.integers(0, n, nb)[:, None] + np.arange(L)) % n).ravel()[:n]]) for _ in range(B)])
def yoy(pi):
    s = pi.copy(); s.index = s.index.tz_localize(None).normalize()
    prev = s.copy(); prev.index = prev.index + pd.Timedelta(days=365)
    j = pd.concat([s.rename("a"), prev.rename("b")], axis=1).dropna(); r = (j.a / j.b - 1) * 100
    return r[r.between(r.quantile(.02), r.quantile(.98))].sort_index()
U = "data/raw"
def read_om(path):
    d = pd.read_csv(path, skiprows=3)
    t = pd.to_datetime(d.time).dt.tz_localize("UTC") - pd.Timedelta(minutes=30)
    return pd.DataFrame({"ghi": d.iloc[:, 1].values, "temp": d.iloc[:, 3].values, "wind": d.iloc[:, 5].values / 3.6}, index=t)
def read_nasa(path):
    L = open(path).readlines(); k = [i for i, l in enumerate(L) if l.startswith("YEAR")][0]; n = pd.read_csv(path, skiprows=k)
    t = pd.to_datetime(dict(year=n.YEAR, month=n.MO, day=n.DY, hour=n.HR)).dt.tz_localize("UTC") + pd.Timedelta(minutes=30)
    return pd.DataFrame({"ghi": n.ALLSKY_SFC_SW_DWN.values, "temp": n.T2M.values, "wind": n.WS2M.values}, index=t).replace(-999, np.nan)
om = pd.concat([read_om(f"{U}/open-meteo-23.80S133.86E558m_2.csv"), pd.read_pickle("paper_out/generic/openmeteo_dkasc.pkl").tz_convert("UTC")[["ghi", "temp", "wind"]]])
na = pd.concat([read_nasa(f"{U}/POWER_Point_Hourly_20150101_20191231_023d76S_133d88E_UTC.csv"), read_nasa(f"{U}/POWER_Point_Hourly_20200101_20231231_023d76S_133d88E_UTC.csv"),
                pd.read_pickle("paper_out/generic/nasa_dkasc.pkl").tz_convert("UTC")[["ghi", "temp", "wind"]]])
om = om[~om.index.duplicated()].sort_index(); na = na[~na.index.duplicated()].sort_index()
def hourly(s):
    u = s.tz_convert("UTC"); h = u.resample("1h").mean().where(u.resample("1h").count() >= 10); h.index = h.index + pd.Timedelta(minutes=30); return h
gh = hourly(df[W + "Global_Horizontal_Radiation"].where(df[W + "Global_Horizontal_Radiation"].between(0, 1400)))
# sensor drift: yearly sum of on-site GHI over online GHI, daylight hours where both exist
drift = {}
for nm, o in [("Open-Meteo", om), ("NASA POWER", na)]:
    j = pd.concat([gh.rename("s"), o.ghi.rename("o")], axis=1).dropna(); j = j[j.o > 50]
    drift[f"sensor/{nm}"] = j.s.groupby(j.index.year).sum() / j.o.groupby(j.index.year).sum()
drift = pd.DataFrame(drift); print(drift.round(3).to_string(), flush=True)
rows = []; SAMP = {}
for nm, o in [("Open-Meteo", om), ("NASA POWER", na)]:
    for lab, (col, kwp, tech, trk, inst) in ARR.items():
        if lab == "A1": continue
        site = Site(lab, -23.762, 133.875, "UTC", kwp, tech, tilt=20, azimuth=0, tracking=trk)
        F = physics_features(o, site)
        y = (df[col] / kwp).clip(lower=0); y = y.where(~((df[W + "Global_Horizontal_Radiation"] > 300) & (y < 0.02)))
        yh = hourly(y).reindex(F.index)
        ok = (F.zenith < 85) & yh.notna() & F.y_phys.notna() & F.temp.notna()
        yr = F.index.year; cnt = ok.groupby(yr).sum(); y0 = int(cnt[cnt > 2000].index.min())
        wk = F.index.isocalendar().week.to_numpy() % 4; tr = ok & (yr == y0); e = pd.Series(np.nan, index=F.index)
        P = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        for f in range(4):
            m = lgb.LGBMRegressor(**P).fit(F.loc[tr & (wk != f), GEN_FEATS], (yh - F.y_phys)[tr & (wk != f)]); s = tr & (wk == f); e[s] = F.y_phys[s] + m.predict(F.loc[s, GEN_FEATS])
        m = lgb.LGBMRegressor(**P).fit(F.loc[tr, GEN_FEATS], (yh - F.y_phys)[tr]); s = ok & (yr > y0); e[s] = F.y_phys[s] + m.predict(F.loc[s, GEN_FEATS])
        g = ok & (F.kt > 0.6) & (F.zenith < 70)
        a, b, n = yh[g].resample("D").sum(), e[g].resample("D").sum(), yh[g].resample("D").count()
        pi = (a / b).where((n >= 4) & (b > 0)).dropna()
        r = yoy(pi); bb = blk(r); SAMP[(lab, nm)] = bb; ann = pi[pi.index.year >= y0].groupby(pi[pi.index.year >= y0].index.year).median()
        trend = np.polyfit(ann.index.values, ann.values / ann.values[0] * 100, 1)[0]
        rows.append(dict(array=lab, source=nm, PLR_yoy=float(r.median()), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)), pairs=len(r), PLR_trend=float(trend)))
        print(nm, lab, round(r.median(), 2), flush=True)
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/plr_multiyear_online.csv", index=False); pd.to_pickle(SAMP, f"{OUT}/plr_online_samples.pkl"); drift.to_csv(f"{OUT}/sensor_vs_online_yearly.csv")
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
'''

# ====================================================================================================
# dkasc_pv_pipeline.py
# ====================================================================================================
FILES['dkasc_pv_pipeline.py'] = r'''
# %% [markdown]
# # Solar PV Power Prediction — DKASC Alice Springs (2024–2025)
#
# **Goal:** Predict PV power from the weather factors that drive it, and forecast the next hour.
#
# **Data:** DKASC, Alice Springs yearly files ("All Individual Technologies, yearly data set with weather data"),
# 5-minute resolution. Train = 2024, Test = 2025 (fully unseen year).
#
# **Two tasks**
# - **Task A — Weather → Power estimation:** given the current weather + sun position, how much power?
#   Compared with two feature sets:
#   - *Station* — everything the on-site weather station measures (incl. tilted irradiance).
#   - *Portable* — only GHI, temperature, humidity + sun geometry. These are the variables that
#     Open-Meteo / ERA5 / NASA POWER provide for **any location, including Pakistan**, so this
#     set tells us how well the model can transfer to South Asia.
# - **Task B — 1-hour-ahead forecasting** on hourly data, against persistence baselines.
#
# Put `Alice_Springs_2024.csv` and `Alice_Springs_2025.csv` in the same folder as this notebook
# (or set `DATA_DIR`).

# %%
import os, warnings, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pvlib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
DATA_DIR = os.environ.get("DKASC_DIR", ".")
OUT_DIR = os.environ.get("OUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LAT, LON, TZ = -23.762, 133.875, "Australia/Darwin"   # DKASC, Alice Springs (ACST, no DST)
W = "101_DKA_WeatherStation_"

# Main array + extra arrays to show the result is not a one-array fluke.
# (Chosen in the quality check below: >99% daytime availability, very high correlation with irradiance.)
MAIN = "78_DKA_M11_3_Phase_Active_Power"
EXTRA = ["93_DKA_M4_A_Phase_Active_Power", "61_DKA_M15_A_Phase_Active_Power",
         "63_DKA_M17_A_Phase_Active_Power", "213_DKA_M16_A_Phase_II_Active_Power",
         "96_DKA_MasterMeter1_Active_Power"]
TARGETS = [MAIN] + EXTRA

# %% [markdown]
# ## 1. Load and regularise
# Every column is read as text first: the raw files contain at least one corrupted cell
# (`0.789099991321"2025-02-04 16:35:00"` in `103_DKA_M1_B_Phase_Active_Power`), which would
# otherwise silently turn a whole column into strings.

# %%
def load_year(year):
    f = os.path.join(DATA_DIR, f"Alice_Springs_{year}.csv")
    cols = pd.read_csv(f, nrows=0).columns
    use = ["timestamp"] + [c for c in cols if "WeatherStation" in c or c.endswith("_Active_Power")]
    return pd.read_csv(f, usecols=use, dtype=str)

raw = pd.concat([load_year(2024), load_year(2025)], ignore_index=True)
raw["timestamp"] = pd.to_datetime(raw["timestamp"])
bad_cells = {}
for c in raw.columns.drop("timestamp"):
    v = pd.to_numeric(raw[c], errors="coerce")
    n_bad = int((raw[c].notna() & v.isna()).sum())
    if n_bad: bad_cells[c] = n_bad
    raw[c] = v.astype("float64")
print("Corrupted (non-numeric) cells:", bad_cells)
raw = raw[["timestamp"] + [c for c in raw.columns if c.startswith(W) or c in TARGETS]]

raw["timestamp"] = raw["timestamp"].dt.round("5min")      # a few stamps are off by seconds
df = raw.groupby("timestamp").mean()
grid = pd.date_range("2024-01-01", "2025-12-31 23:55", freq="5min")
print(f"Missing 5-min stamps: {len(grid.difference(df.index))} of {len(grid)}")
df = df.reindex(grid); df.index.name = "timestamp"

# %% [markdown]
# ## 2. Data-quality audit (weather station)

# %%
wcols = [c for c in df.columns if c.startswith(W)]
audit = pd.DataFrame({
    "missing_%": df[wcols].isna().mean() * 100,
    "min": df[wcols].min(), "median": df[wcols].median(), "max": df[wcols].max(),
}).round(2)
audit.index = [c.replace(W, "") for c in audit.index]
print(audit.to_string())

wd = df[W + "Wind_Direction"]
print("\nWind_Direction std of hourly means:", round(wd.groupby(wd.index.hour).mean().std(), 2),
      "-> sensor is stuck around", round(wd.median(), 1), "deg; dropped")
print("Wind_Speed is empty -> dropped")
ghi_avail = df[W + "Global_Horizontal_Radiation"].notna().groupby(df.index.to_period("M")).mean()
print("\nMonths with <90% weather availability:\n", ghi_avail[ghi_avail < .9].round(3))

# %% [markdown]
# ## 3. Cleaning rules
# | Issue | Rule |
# |---|---|
# | Irradiance spikes (GHI up to 661,657 W/m²) | GHI/GTI > 1400 W/m², DHI/DTI > 1000 → NaN |
# | RH slightly above 100 % | clip to 100 |
# | Daily rainfall 314,126 mm | > 300 mm → NaN |
# | Wind speed empty, wind direction stuck | dropped |
# | Power spikes | > 1.3 × daytime p99.9 → NaN |
# | Small negative night power | clipped to 0 |
# | Outages (sunny but ~0 kW) | GHI > 300 W/m² and power < 2 % of capacity → removed |
# | Stuck power readings | same value for ≥ 1 h in daylight → removed |

# %%
def clean_weather(d):
    d = d.copy()
    for c in ["Global_Horizontal_Radiation", "Radiation_Global_Tilted"]:
        d[W + c] = d[W + c].where(d[W + c].between(0, 1400))
    for c in ["Diffuse_Horizontal_Radiation", "Radiation_Diffuse_Tilted"]:
        d[W + c] = d[W + c].where(d[W + c].between(0, 1000))
    d[W + "Weather_Relative_Humidity"] = d[W + "Weather_Relative_Humidity"].clip(0, 100)
    d[W + "Weather_Temperature_Celsius"] = d[W + "Weather_Temperature_Celsius"].where(
        d[W + "Weather_Temperature_Celsius"].between(-10, 55))
    d[W + "Weather_Daily_Rainfall"] = d[W + "Weather_Daily_Rainfall"].where(
        d[W + "Weather_Daily_Rainfall"].between(0, 300))
    return d.drop(columns=[W + "Wind_Speed", W + "Wind_Direction"])

df = clean_weather(df)

# Sun geometry + clear-sky irradiance (physics features, available anywhere on Earth)
loc = pvlib.location.Location(LAT, LON, tz=TZ)
idx_tz = df.index.tz_localize(TZ)
sp = loc.get_solarposition(idx_tz)
cs = loc.get_clearsky(idx_tz, model="ineichen")
df["zenith"] = sp["apparent_zenith"].values
df["azimuth"] = sp["azimuth"].values
df["cos_zenith"] = np.cos(np.radians(df["zenith"])).clip(lower=0)
df["ghi_clear"] = cs["ghi"].values
df["kt"] = (df[W + "Global_Horizontal_Radiation"] / df["ghi_clear"].where(df["ghi_clear"] > 20)).clip(0, 1.5)
doy = df.index.dayofyear; hod = df.index.hour + df.index.minute / 60
df["doy_sin"], df["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24)

TRAIN = df.index.year == 2024
TEST = df.index.year == 2025
DAY = df["zenith"] < 85

def clean_power(s):
    """Returns cleaned power, capacity proxy (from 2024 only) and a report."""
    s = s.copy()
    s[s < 0] = 0.0
    s[~DAY & s.notna()] = s[~DAY & s.notna()].clip(upper=0.0)   # night = 0
    cap = s[TRAIN & DAY].quantile(0.999)
    rep = {"spikes": int((s > 1.3 * cap).sum())}
    s[s > 1.3 * cap] = np.nan
    ghi = df[W + "Global_Horizontal_Radiation"]
    outage = DAY & (ghi > 300) & (s < 0.02 * cap)
    rep["outage_points"] = int(outage.sum()); s[outage] = np.nan
    run = s.diff().fillna(1).ne(0).cumsum()
    runlen = s.groupby(run).transform("size")
    stuck = DAY & (runlen >= 12) & (s > 0.05 * cap)
    rep["stuck_points"] = int(stuck.sum()); s[stuck] = np.nan
    rep["capacity_proxy_kW"] = round(float(cap), 2)
    return s, cap, rep

power, CAP, reports = {}, {}, {}
for t in TARGETS:
    power[t], CAP[t], reports[t] = clean_power(df[t])
print(pd.DataFrame(reports).T.astype({"spikes": int, "outage_points": int, "stuck_points": int}).to_string())

# %% [markdown]
# ## 4. Feature sets

# %%
STATION = [W + "Global_Horizontal_Radiation", W + "Diffuse_Horizontal_Radiation",
           W + "Radiation_Global_Tilted", W + "Radiation_Diffuse_Tilted",
           W + "Weather_Temperature_Celsius", W + "Weather_Relative_Humidity",
           W + "Weather_Daily_Rainfall",
           "zenith", "azimuth", "cos_zenith", "ghi_clear", "kt",
           "doy_sin", "doy_cos", "hour_sin", "hour_cos"]
PORTABLE = [W + "Global_Horizontal_Radiation", W + "Weather_Temperature_Celsius",
            W + "Weather_Relative_Humidity",
            "zenith", "azimuth", "cos_zenith", "ghi_clear", "kt",
            "doy_sin", "doy_cos", "hour_sin", "hour_cos"]
NICE = {c: c.replace(W, "").replace("Weather_", "").replace("_Celsius", "") for c in STATION}

def make_xy(target, feats):
    y = power[target] / CAP[target]                     # capacity factor (0–1)
    d = df[feats].assign(y=y)
    d = d[DAY].dropna()
    return d[feats], d["y"]

# %% [markdown]
# ## 5. Task A — models

# %%
def metrics(y, p, cap):
    rmse = np.sqrt(mean_squared_error(y, p))
    return {"RMSE_kW": rmse * cap, "MAE_kW": mean_absolute_error(y, p) * cap,
            "nRMSE_%": rmse * 100, "nMAE_%": mean_absolute_error(y, p) * 100, "R2": r2_score(y, p)}

def models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5,
                                               n_jobs=-1, random_state=SEED),
        "MLP (ANN)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True,
                                   max_iter=200, random_state=SEED)),
        "XGBoost": xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=7, subsample=0.8,
                                    colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=63,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      random_state=SEED, verbose=-1),
    }

def run_task_a(target, feats, model_names=None):
    X, y = make_xy(target, feats)
    tr, te = X.index.year == 2024, X.index.year == 2025
    rows, preds = [], {}
    for name, m in models().items():
        if model_names and name not in model_names: continue
        m.fit(X[tr], y[tr])
        p = np.clip(m.predict(X[te]), 0, 1.1)
        preds[name] = pd.Series(p, index=X.index[te])
        rows.append({"model": name, **metrics(y[te], p, CAP[target])})
    return pd.DataFrame(rows).set_index("model"), preds, (X, y, tr, te)

res_station, preds_station, data_station = run_task_a(MAIN, STATION)
res_portable, preds_portable, _ = run_task_a(MAIN, PORTABLE)
print(f"MAIN array: {MAIN}  (capacity proxy {CAP[MAIN]:.2f} kW)")
print("\nStation features (test year 2025):\n", res_station.round(3).to_string())
print("\nPortable features (test year 2025):\n", res_portable.round(3).to_string())
res_station.round(4).to_csv(f"{OUT_DIR}/taskA_main_station.csv")
res_portable.round(4).to_csv(f"{OUT_DIR}/taskA_main_portable.csv")

# %% [markdown]
# ### Robustness across arrays (LightGBM)

# %%
rows = []
for t in TARGETS:
    for fs_name, fs in [("Station", STATION), ("Portable", PORTABLE)]:
        r, _, _ = run_task_a(t, fs, ["LightGBM"])
        rows.append({"array": t.replace("_Active_Power", ""), "features": fs_name,
                     "capacity_kW": round(CAP[t], 2), **r.loc["LightGBM"].to_dict()})
multi = pd.DataFrame(rows)
print(multi.round(3).to_string(index=False))
multi.round(4).to_csv(f"{OUT_DIR}/taskA_all_arrays.csv", index=False)

# %% [markdown]
# ### Which factors drive generation? (SHAP, LightGBM, station features)

# %%
X, y, tr, te = data_station
lgbm = models()["LightGBM"].fit(X[tr], y[tr])
Xs = X[te].sample(5000, random_state=SEED)
sv = shap.TreeExplainer(lgbm).shap_values(Xs)
imp = pd.Series(np.abs(sv).mean(0), index=[NICE[c] for c in X.columns]).sort_values()
print((imp / imp.sum() * 100).round(2).sort_values(ascending=False).to_string())
imp.to_csv(f"{OUT_DIR}/shap_importance.csv")

plt.figure(figsize=(7, 5))
shap.summary_plot(sv, Xs.rename(columns=NICE), show=False, max_display=12)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig_shap_summary.png", dpi=200); plt.show()

# %%
# Predicted vs actual on sample days of 2025 (one clear, one cloudy)
best = preds_station["LightGBM"]
act = y[te]
daily_kt = df.loc[DAY & TEST, "kt"].resample("D").mean()
clear_day = daily_kt[daily_kt.index.month == 9].idxmax().date()
cloudy_day = daily_kt[(daily_kt > 0.3) & (daily_kt < 0.65)].index[5].date()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, d, title in [(axes[0], clear_day, "Clear day"), (axes[1], cloudy_day, "Cloudy day")]:
    s = str(d)
    ax.plot(act.loc[s] * CAP[MAIN], label="Actual", lw=2)
    ax.plot(best.loc[s] * CAP[MAIN], label="LightGBM", lw=1.5, ls="--")
    ax.set_title(f"{title} ({s})"); ax.set_xlabel("Time"); ax.tick_params(axis="x", rotation=45)
axes[0].set_ylabel("Power (kW)"); axes[0].legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig_days.png", dpi=200); plt.show()

plt.figure(figsize=(4.6, 4.4))
plt.hexbin(act * CAP[MAIN], best * CAP[MAIN], gridsize=60, bins="log", cmap="Blues")
m = CAP[MAIN] * 1.05; plt.plot([0, m], [0, m], "k--", lw=1)
plt.xlabel("Actual (kW)"); plt.ylabel("Predicted (kW)"); plt.title("LightGBM, test year 2025")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig_scatter.png", dpi=200); plt.show()

# %% [markdown]
# ## 6. Task B — 1-hour-ahead forecasting (hourly data)
# Inputs at hour *t*: last 3 hours of power, current weather, and the *known* sun geometry /
# clear-sky irradiance of hour *t+1*. Target: mean power of hour *t+1*.

# %%
def run_task_b(target):
    h = df[[W + "Global_Horizontal_Radiation", W + "Weather_Temperature_Celsius",
            W + "Weather_Relative_Humidity", "kt", "ghi_clear", "cos_zenith", "zenith",
            "doy_sin", "doy_cos", "hour_sin", "hour_cos"]].copy()
    h["cf"] = power[target] / CAP[target]
    h = h.resample("1h").mean()
    cf_clear = h["ghi_clear"] / h["ghi_clear"].max()
    h["csi_power"] = h["cf"] / cf_clear.where(h["ghi_clear"] > 50)       # clear-sky index of power
    X = pd.DataFrame(index=h.index)
    for k in (0, 1, 2): X[f"cf_lag{k}"] = h["cf"].shift(k)
    X["csi_lag0"] = h["csi_power"]
    for c in [W + "Global_Horizontal_Radiation", W + "Weather_Temperature_Celsius",
              W + "Weather_Relative_Humidity", "kt"]: X[c] = h[c]
    for c in ["ghi_clear", "cos_zenith", "doy_sin", "doy_cos", "hour_sin", "hour_cos"]:
        X[c + "_next"] = h[c].shift(-1)
    y = h["cf"].shift(-1)
    pers = h["cf"]                                                         # naive persistence
    smart = (h["csi_power"].clip(0, 1.3) * cf_clear.shift(-1)).fillna(0)    # clear-sky persistence
    ok = (h["zenith"].shift(-1) < 85) & X.notna().all(axis=1) & y.notna()
    X, y, pers, smart = X[ok], y[ok], pers[ok], smart[ok]
    tr, te = X.index.year == 2024, X.index.year == 2025
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    m.fit(X[tr], y[tr])
    p = np.clip(m.predict(X[te]), 0, 1.1)
    out = {"Persistence": metrics(y[te], pers[te], CAP[target]),
           "Smart persistence": metrics(y[te], smart[te], CAP[target]),
           "LightGBM": metrics(y[te], p, CAP[target])}
    out = pd.DataFrame(out).T
    ref = out.loc["Smart persistence", "RMSE_kW"]
    out["Skill_vs_smart_%"] = (1 - out["RMSE_kW"] / ref) * 100
    return out

res_b = run_task_b(MAIN)
print(res_b.round(3).to_string())
res_b.round(4).to_csv(f"{OUT_DIR}/taskB_main.csv")

# %% [markdown]
# ## 7. Summary for the paper

# %%
summary = {
    "data": "DKASC Alice Springs, 5-min, train 2024 / test 2025",
    "main_array": MAIN, "capacity_proxy_kW": round(CAP[MAIN], 2),
    "taskA_best_station": res_station["RMSE_kW"].idxmin(),
    "taskA_station_LightGBM": res_station.loc["LightGBM"].round(4).to_dict(),
    "taskA_portable_LightGBM": res_portable.loc["LightGBM"].round(4).to_dict(),
    "taskB": res_b.round(4).to_dict(orient="index"),
    "corrupted_cells": bad_cells,
}
with open(f"{OUT_DIR}/summary.json", "w") as f: json.dump(summary, f, indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
'''

# ====================================================================================================
# export_outputs.py
# ====================================================================================================
FILES['export_outputs.py'] = r'''
"""Collects every figure and table of the paper and its supplement into outputs/ and zips them.
Tables are read from the LaTeX sources that the pipeline writes (main.tex and supplementary.tex) and saved as CSV, as
LaTeX and as one Excel workbook; figures are copied as PDF and rendered as 300-dpi PNG."""
import os, re, glob, shutil, zipfile
import pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
O = "outputs"; shutil.rmtree(O, ignore_errors=True)
for d in ("figures", "tables/csv", "tables/latex"): os.makedirs(f"{O}/{d}")

def clean(s):
    s = re.sub(r"\\makecell(\[[^\]]*\])?\{([^{}]*)\}", lambda m: m.group(2).replace("\\\\", " "), s)
    for _ in range(3): s = re.sub(r"\\(textbf|textit|emph|mathrm|text|textsc|underline|mbox)\{([^{}]*)\}", r"\2", s)
    s = re.sub(r"~?\\cite[tp]?\{[^}]*\}", "", s); s = re.sub(r"\\(ref|label)\{[^}]*\}", "", s)
    s = s.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_").replace("$", "").replace("~", " ").replace("---", "—").replace("--", "–")
    s = s.replace("\\pm", "±").replace("\\circ", "°").replace("^\\dagger", "†").replace("\\dagger", "†").replace("\\times", "×").replace("\\le", "≤").replace("\\ge", "≥")
    s = s.replace("\\eta", "η").replace("\\tau", "τ").replace("\\lambda", "λ").replace("\\delta", "δ").replace("\\alpha", "α").replace("\\rho", "ρ").replace("\\sigma", "σ")
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", s); s = s.replace("{", "").replace("}", "").replace("^", "")
    return re.sub(r"\s+", " ", s).strip()

def cells(row):
    out = []
    for c in re.split(r"(?<!\\)&", row):
        m = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}\s*$", c, re.S)
        if m: out += [clean(m.group(2))] + [""] * (int(m.group(1)) - 1)
        else: out.append(clean(c))
    return out

def tables(tex):
    for m in re.finditer(r"\\begin\{(table\*?|longtable)\}(.*?)\\end\{\1\}", tex, re.S):
        body = m.group(2)
        cap = re.search(r"\\caption(\[[^\]]*\])?\{", body); caption = ""
        if cap:                                   # balanced braces
            i, depth = cap.end(), 1
            while depth and i < len(body): depth += {"{": 1, "}": -1}.get(body[i], 0); i += 1
            caption = clean(body[cap.end():i - 1])
        lab = re.search(r"\\label\{([^}]*)\}", body)
        t = re.search(r"\\begin\{tabular\*?\}(\{[^}]*\})?(\{(?:[^{}]|\{[^{}]*\})*\})(.*?)\\end\{tabular\*?\}", body, re.S)
        rows_src = t.group(3) if t else re.sub(r"^\{(?:[^{}]|\{[^{}]*\})*\}", "", body.strip())
        rows_src = re.sub(r"\\caption(\[[^\]]*\])?\{.*?\}\s*\\\\", "", rows_src, flags=re.S)
        rows_src = re.sub(r"\\makecell(\[[^\]]*\])?\{([^{}]*)\}", lambda m: m.group(2).replace("\\\\", " "), rows_src)
        rows = []
        for r in re.split(r"\\\\(?:\[[^\]]*\])?", rows_src):
            r = re.sub(r"\\(toprule|midrule|bottomrule|hline|endfirsthead|endhead|endfoot|endlastfoot|addlinespace)(\[[^\]]*\])?", "", r)
            r = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", r).strip()
            if not r or r.startswith("\\caption") or r.startswith("\\label"): continue
            c = cells(r)
            if any(x for x in c): rows.append(c)
        if rows: yield (lab.group(1) if lab else ""), caption, rows, m.group(0)

def dump(src, prefix, start=1):
    tex = open(src).read(); sheets = {}
    for k, (lab, cap, rows, raw) in enumerate(tables(tex), start):
        w = max(len(r) for r in rows); rows = [r + [""] * (w - len(r)) for r in rows]
        slug = "_".join(re.sub(r"[^A-Za-z0-9 ]+", " ", cap).split()[:5]) or "table"
        name = f"{prefix}{k:02d}_{slug}"
        head, data = rows[0], [r for r in rows[1:] if r != rows[0]]          # longtables repeat their header
        if "" in head[1:] and data and all(c for c in data[0]):                  # two header rows (grouped columns)
            top, last = [], ""
            for c in head: last = c or last; top.append(last)
            sub = data[0]; head = [" ".join(x for x in (t, b) if x) for t, b in zip(top, sub)]; data = [r for r in data if r != sub]
        cols, seen = [], {}
        for i, c in enumerate(head):
            c = c or f"col{i}"; seen[c] = seen.get(c, 0) + 1; cols.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
        df = pd.DataFrame(data, columns=cols)
        df.to_csv(f"{O}/tables/csv/{name}.csv", index=False)
        open(f"{O}/tables/latex/{name}.tex", "w").write(raw)
        sheets[name[:31]] = (df, cap)
    return sheets

S = {}
if os.path.exists("journal/main.tex"): S.update(dump("journal/main.tex", "Table_"))
if os.path.exists("journal/supplementary.tex"): S.update(dump("journal/supplementary.tex", "Table_S"))
with pd.ExcelWriter(f"{O}/tables/all_tables.xlsx") as xw:
    idx = pd.DataFrame([(k, cap) for k, (_, cap) in S.items()], columns=["sheet", "caption"]); idx.to_excel(xw, sheet_name="index", index=False)
    for k, (df, cap) in S.items(): df.to_excel(xw, sheet_name=k, index=False)
for f in glob.glob("journal/tab_*.tex"): shutil.copy(f, f"{O}/tables/latex/")
print("tables:", len(S))

try:
    import pymupdf as fitz
except ImportError:
    try: import fitz
    except ImportError: fitz = None
for f in sorted(glob.glob("journal/figures/*")):
    if os.path.basename(f).startswith("cand_") or "placeholder" in f: continue
    shutil.copy(f, f"{O}/figures/")
    if fitz and f.endswith(".pdf"):
        doc = fitz.open(f); doc[0].get_pixmap(dpi=300).save(f"{O}/figures/{os.path.basename(f)[:-4]}.png")
print("figures:", len(glob.glob(f"{O}/figures/*")))
for f in ("journal/main.pdf", "journal/supplementary.pdf", "journal/main.tex", "journal/supplementary.tex"):
    if os.path.exists(f): shutil.copy(f, O)
with zipfile.ZipFile("paper_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{O}/**/*", recursive=True):
        if os.path.isfile(f): z.write(f, f)
print("written paper_outputs.zip")
'''

# ====================================================================================================
# gen_tables_v10.py
# ====================================================================================================
FILES['gen_tables_v10.py'] = r'''
"""Generates the result tables (LaTeX) from the result files and prints the key numbers for the text."""
import os, json, sys, numpy as np, pandas as pd
G = "paper_out/generic"; MY = "paper_out/multiyear"; J = "journal"
SITES = [("DKASC", "Australia (5)"), ("HKUST", "Hong Kong (33)"), ("BR-PVGen", "Brazil (29)")]
f1 = lambda v: "--" if v is None or not np.isfinite(v) else f"{v:.1f}"
f2 = lambda v: "--" if v is None or not np.isfinite(v) else f"{v:.2f}"
which = sys.argv[1:] or ["robust", "main", "models", "backtest", "intervals", "alerts"]
SEL = json.load(open(f"{G}/robust_v3_selected.json")) if os.path.exists(f"{G}/robust_v3_selected.json") else {}
# ------------------------------------------------------------------ robustness (B2, B4, E3, E9)
if "robust" in which:
    r = pd.read_csv(f"{G}/robust_v3.csv"); r = r[r.stage == "test"]
    COND = ["none", "bias -15%", "bias +10%", "drift +1%/month", "soiling", "cosine", "spikes", "stuck", "missing", "dropouts", "shading", "time shift", "10 dB", "5 dB", "2 dB", "2 dB AR"]
    CL = ["Clean", "$-15$\\%", "$+10$\\%", "Drift", "Soiling", "Cosine", "Spikes", "Frozen", "Gaps$^*$", "Drop-outs$^*$", "Shading", "Clock", "10 dB", "5 dB", "2 dB", "2 dB AR"]
    out = [r"""\begin{table*}[!t]
\caption{Ablation of the twin under sensor faults and noise on the 38 systems with online weather: median hourly nRMSE (\% of nameplate) on the test period; last column: monthly energy nMAE (\%) with a healthy sensor. Every configuration except the first two rows is self-tuned; the clean-trained learner is the twin's Extra Trees. Australia: live reference (previous-day NWP run); Hong Kong: NASA POWER. Recalibration rule selected on validation (Supplementary Table~S6). NI: noise injection. $^*$Raw-sensor models cover only the hours with a reading; the twin covers all hours. Bold: lowest per column and site.}
\label{tab:robust}
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l""" + "c" * len(COND) + r"""c}
\toprule
 & \multicolumn{6}{c}{Slow, multiplicative errors} & \multicolumn{4}{c}{Hour-to-hour errors} & \multicolumn{2}{c}{Other} & \multicolumn{4}{c}{Noise (SNR)} & Monthly \\
\cmidrule(lr){2-7}\cmidrule(lr){8-11}\cmidrule(lr){12-13}\cmidrule(lr){14-17}\cmidrule(lr){18-18}
Configuration & """ + " & ".join(CL) + r""" & clean \\
\midrule"""]
    for site, ref, lab in [("DKASC", "NWP (live)", "Australia (5), live NWP reference"), ("HKUST", "NASA POWER", "Hong Kong (33), NASA POWER reference")]:
        sel = SEL[site]; d = r[(r.site == site) & (r.ref == ref)]
        ROWS = [("Physics + scale (no training, static)", "Physics + scale"), ("Extra Trees, raw sensor (static)", "Stacked, raw sensor (static)"),
                ("Extra Trees, raw sensor", "Stacked, raw sensor"), ("\\quad + repair", f"Ablation + repair [{sel}]"), ("\\quad + recalibration", f"Ablation + recalibration [{sel}]"),
                ("\\quad + fusion", f"Ablation + fusion [{sel}]"), ("\\quad + switching = full twin", f"Twin [{sel}]"), ("LightGBM + online features, NI", "LightGBM + online features")]
        if site == "DKASC": ROWS.append(("Full twin, NASA POWER reference (archive)", "NASA"))
        out.append(r"\multicolumn{18}{l}{\textit{" + lab + r"}}\\")
        tab = {}
        for rl, m in ROWS:
            dd = r[(r.site == site) & (r.ref == "NASA POWER") & (r.model == f"Twin [{sel}]")] if m == "NASA" else d[d.model == m]
            tab[rl] = (dd.groupby("cond").nRMSE.median().reindex(COND), dd[dd.cond == "none"].monthly.median())
        best = pd.DataFrame({k: v[0] for k, v in tab.items() if not k.startswith("Full twin, NASA") and not k.startswith("Physics")}).min(axis=1)
        for rl, (v, mo) in tab.items():
            cells = []
            for c, x in zip(COND, v.values):
                s_ = f1(x); cells.append(f"\\textbf{{{s_}}}" if np.isfinite(x) and abs(x - best[c]) < 0.05 and not rl.startswith(("Full twin, NASA", "Physics")) else s_)
            out.append(f"{rl} & " + " & ".join(cells) + f" & {f2(mo)} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"; out.append(r"\end{tabular}}"); out.append(r"\end{table*}")
    open(f"{J}/tab_robust.tex", "w").write("\n".join(out))
    # numbers for the text
    for site, ref in [("DKASC", "NWP (live)"), ("HKUST", "NASA POWER"), ("DKASC", "NASA POWER")]:
        d = r[(r.site == site) & (r.ref == ref)]; t = d.groupby(["model", "cond"]).nRMSE.median().unstack()
        print(site, ref); print(t.loc[[m for m in t.index if not m.startswith("Ablation") or SEL[site] in m]].round(2).to_string())
        print("monthly clean", d[d.cond == "none"].groupby("model").monthly.median().round(2).to_string())
    # recalibration share (sensor-state classification)
    rs = pd.read_csv(f"{G}/robust_v3.csv"); rs = rs[(rs.stage == "test") & rs.model.str.contains("share")]
    print(rs.groupby(["site", "ref", "model", "cond"])[["nRMSE", "monthly"]].median().unstack("cond").round(2).to_string())
# ------------------------------------------------------------------ main table (B6)
if "main" in which:
    EV = pd.read_csv(f"{G}/estimation_v10.csv"); MD = pd.read_csv(f"{G}/metadata_v10.csv"); IV = pd.read_csv(f"{G}/intervals_v10.csv")
    r = pd.read_csv(f"{G}/robust_v3.csv"); r = r[(r.stage == "test") & (r.cond == "none")]
    st = pd.read_csv(f"{G}/estimation_v10_main.csv")
    def med(df, site, col): g = df[df.site == site][col]; return g.median() if len(g) else np.nan
    L = [r"""\begin{table*}[!t]
\caption{Accuracy of the twin by configuration (RQ1): median over systems on the test periods. Hourly errors in \% of nameplate (daylight hours); daily and monthly errors in \% of the mean daily or monthly energy. Self-tuning: global 7-day factor. The last block is the full twin with the sensor-health layer on the systems with online weather (Australia: live NWP reference; Hong Kong: NASA POWER), with a healthy sensor. $^\dagger$38 systems with online weather.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccc}
\toprule
Configuration & Metric & Australia (5) & Hong Kong (33) & Brazil (29) \\
\midrule"""]
    ref = MD[MD.case == "reference"]
    for tuned, lab in [(False, "Physics + scale, no training"), (True, "Physics + scale, self-tuned, no training")]:
        g = ref[ref.self_tuning == tuned]
        L.append(f"{lab} & hourly nRMSE & " + " & ".join(f1(med(g, s, 'nRMSE')) for s, _ in SITES) + r" \\")
        L.append(f" & monthly nMAE & " + " & ".join(f2(med(g, s, 'monthly_nMAE')) for s, _ in SITES) + r" \\")
    L.append(r"\midrule")
    for tuned, lab in [(False, "Extra Trees, static (1 year)"), (True, "Twin without sensor layer (Extra Trees, self-tuned)")]:
        g = st[st.self_tuning == tuned]
        for col, ml, f in [("nRMSE", "hourly nRMSE", f2), ("nMAE", "hourly nMAE", f2), ("daily_nMAE", "daily nMAE", f2), ("monthly_nMAE", "monthly nMAE", f2)]:
            L.append(f"{lab if col == 'nRMSE' else ''} & {ml} & " + " & ".join(f(med(g, s, col)) for s, _ in SITES) + r" \\")
    a = IV[(IV.method == "ACI") & (IV.level == 0.8)]
    L.append(r" & 80\% interval coverage & " + " & ".join(f"{med(a, s, 'coverage'):.2f}" for s, _ in SITES) + r" \\")
    L.append(r" & 80\% interval width & " + " & ".join(f1(med(a, s, 'width')) for s, _ in SITES) + r" \\")
    L.append(r"\midrule")
    for m, lab in [("Stacked, raw sensor", "Twin without sensor layer, 38 systems$^\\dagger$"), ("TWIN", "Full twin with sensor-health layer, 38 systems$^\\dagger$")]:
        vals_h, vals_m = [], []
        for s, _ in SITES:
            if s == "BR-PVGen": vals_h.append("--"); vals_m.append("--"); continue
            ref_ = "NWP (live)" if s == "DKASC" else "NASA POWER"; mm = f"Twin [{SEL[s]}]" if m == "TWIN" else m
            g = r[(r.site == s) & (r.ref == ref_) & (r.model == mm)]; vals_h.append(f2(g.nRMSE.median())); vals_m.append(f2(g.monthly.median()))
        L.append(f"{lab} & hourly nRMSE & " + " & ".join(vals_h) + r" \\"); L.append(f" & monthly nMAE & " + " & ".join(vals_m) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{J}/tab_main.tex", "w").write("\n".join(L))
    print(st.groupby(["self_tuning", "site"])[["nRMSE", "nMAE", "daily_nMAE", "monthly_nMAE"]].median().round(2).to_string())
    for s, _ in SITES:
        a_ = st[(st.site == s) & ~st.self_tuning].set_index("system"); b_ = st[(st.site == s) & st.self_tuning].set_index("system").reindex(a_.index)
        print(s, "self-tuning better hourly", int((b_.nRMSE < a_.nRMSE).sum()), "monthly", int((b_.monthly_nMAE < a_.monthly_nMAE).sum()), "of", len(a_))
# ------------------------------------------------------------------ model choice (B1)
if "models" in which:
    EV = pd.read_csv(f"{G}/estimation_v10.csv")
    ORDER = ["Hybrid (physics features)", "Hybrid + time (LightGBM)", "Hybrid + time (CatBoost)", "Hybrid + time (XGBoost)", "Hybrid + time (Extra Trees)", "Black box (LightGBM)", "MLP (physics + time)", "Mean ensemble (all)", "Stacked ensemble"]
    LAB = {"Hybrid (physics features)": "Hybrid (physics features)", "Hybrid + time (LightGBM)": "Hybrid + time, LightGBM", "Hybrid + time (CatBoost)": "Hybrid + time, CatBoost",
           "Hybrid + time (XGBoost)": "Hybrid + time, XGBoost", "Hybrid + time (Extra Trees)": "Hybrid + time, Extra Trees (twin)", "Black box (LightGBM)": "Black box, LightGBM",
           "MLP (physics + time)": "MLP (physics + time)", "Mean ensemble (all)": "Mean of the seven", "Stacked ensemble": "Stacked ensemble"}
    MN = pd.read_csv(f"{G}/estimation_v10_main.csv").set_index(["site", "system", "self_tuning"])
    et = EV.model == "Hybrid + time (Extra Trees)"
    EV.loc[et, "nRMSE"] = [MN.loc[(a, b, c)].nRMSE for a, b, c in zip(EV[et].site, EV[et].system, EV[et].self_tuning)]
    T = EV[EV.self_tuning].groupby(["model", "site"])[["val_nRMSE", "nRMSE"]].median()
    TS = EV[~EV.self_tuning].groupby(["model", "site"])[["val_nRMSE", "nRMSE"]].median()
    L = [r"""\begin{table*}[!t]
\caption{Model choice (RQ1): median hourly nRMSE (\%) of every candidate on the validation fold (last quarter of the training year, learners trained on the first three quarters; stack weights fitted on the third quarter), on which the learner was chosen, and on the test period, both self-tuned (static values in Supplementary Table~S8). Bold: lowest validation error per site.}
\label{tab:models}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Learner & validation & test & validation & test & validation & test \\
\midrule"""]
    best = {s: T.xs(s, level="site").val_nRMSE.min() for s, _ in SITES}
    for m in ORDER:
        cells = []
        for s, _ in SITES:
            v = T.loc[(m, s)]; vb = f2(v.val_nRMSE); cells += [f"\\textbf{{{vb}}}" if abs(v.val_nRMSE - best[s]) < 0.005 else vb, f2(v.nRMSE)]
        L.append(f"{LAB[m]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{J}/tab_models.tex", "w").write("\n".join(L))
    print(T.unstack("site").round(2).to_string()); print(TS.unstack("site").round(2).to_string())
    # supplementary static table
    S = [r"""\begin{table}[!htbp]\centering\footnotesize
\caption{Model choice without self-tuning: median hourly nRMSE (\%) of every candidate on the validation fold (last quarter of the training year) and on the test period (static models).}\label{tab:s12}
\begin{tabular}{lcccccc}\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Learner & val. & test & val. & test & val. & test \\ \midrule"""]
    for m in ORDER: S.append(f"{LAB[m]} & " + " & ".join(f"{f2(TS.loc[(m, s)].val_nRMSE)} & {f2(TS.loc[(m, s)].nRMSE)}" for s, _ in SITES) + r" \\")
    S.append(r"\bottomrule\end{tabular}\end{table}"); open(f"{J}/tab_s12.tex", "w").write("\n".join(S))
# ------------------------------------------------------------------ backtest + locked 2026 (B5, E2)
if "backtest" in which:
    B = pd.read_csv(f"{MY}/backtest_v10.csv")
    MODS = ["Physics + scale", "Stacked (static)", "Stacked, self-tuned (raw sensor)", "Twin (sensor-health layer)"]
    L = [r"""\begin{table*}[!t]
\caption{Rolling-origin backtest at DKASC and locked confirmatory test (RQ1, RQ3): train on year $Y$, test on year $Y+1$; four fixed arrays (2023 missing); last row: design frozen before the 2026 data were used, all five arrays, test 1 January--11 February 2026. Median over arrays of the hourly nRMSE (\% of nameplate) and the monthly energy nMAE (\% of the mean monthly energy; 2026: January only). One pipeline and one self-tuning rule for all columns. Reference of the sensor-health layer: archive weather until 2022, live NWP from 2024.}
\label{tab:backtest}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccccc}
\toprule
 & & \multicolumn{4}{c}{Hourly nRMSE} & \multicolumn{4}{c}{Monthly nMAE} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Train/test & Arrays & \makecell{physics\\+ scale} & static & \makecell{self-\\tuned} & \makecell{full\\twin} & \makecell{physics\\+ scale} & static & \makecell{self-\\tuned} & \makecell{full\\twin} \\
\midrule"""]
    for (ytr, yte), g in B.groupby(["train", "test"]):
        h = g.groupby("model").nRMSE.median().reindex(MODS); m = g.groupby("model").monthly_nMAE.median().reindex(MODS)
        if yte == 2026:
            # monthly metric not defined for six weeks: energy error over the test period from the daily nMAE column is not the same; use period energy bias
            pass
        lab = f"{ytr}/{yte}" + (" (station fault)" if yte == 2016 else "") + (" (locked)" if yte == 2026 else "")
        if yte == 2026: L.append(r"\midrule")
        L.append(f"{lab} & {g.array.nunique()} & " + " & ".join(f2(v) for v in h.values) + " & " + " & ".join(f2(v) for v in m.values) + r" \\")
    nb = B[B.test < 2026]
    L.append(r"\midrule")
    L.append(f"Mean of {nb.groupby(['array', 'train']).ngroups} array-years & & " + " & ".join(f2(nb[nb.model == mm].nRMSE.mean()) for mm in MODS) + " & " + " & ".join(f2(nb[nb.model == mm].monthly_nMAE.mean()) for mm in MODS) + r" \\")
    nf = nb[nb.test != 2016]
    L.append(f"Mean without the fault year & & " + " & ".join(f2(nf[nf.model == mm].nRMSE.mean()) for mm in MODS) + " & " + " & ".join(f2(nf[nf.model == mm].monthly_nMAE.mean()) for mm in MODS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{J}/tab_backtest.tex", "w").write("\n".join(L))
    print(B.pivot_table(index=["train", "test"], columns="model", values=["nRMSE", "monthly_nMAE"], aggfunc="median").round(2).to_string())
    print(B.groupby(["test", "model"])[["recal", "repaired", "switched"]].median().round(3).to_string())
# ------------------------------------------------------------------ intervals (RQ2, E7)
if "intervals" in which:
    I = pd.read_csv(f"{G}/intervals_v10.csv"); C = pd.read_csv(f"{G}/intervals_v10_cond.csv")
    L = [r"""\begin{table*}[!t]
\caption{Calibration and sharpness of the prediction intervals (RQ2): median over systems on the test periods. Upper block: coverage (PICP) and mean width (\% of nameplate) of the twin's intervals from recent errors, without and with adaptive conformal inference (ACI). Lower block, 80\% level: PICP, Winkler score and mean pinball loss (\% of nameplate; lower is better) of the twin and of quantile-regression baselines (LightGBM with quantile loss; split conformalized quantile regression, CQR; CQR with the same ACI update). CRPS of the twin's predictive distribution (19 quantiles of recent relative errors): CRPS_VALUES.}
\label{tab:intervals}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccc}
\toprule
Nominal & Method & Australia (5) & Hong Kong (33) & Brazil (29) \\
\midrule"""]
    for lev in (0.5, 0.7, 0.8, 0.9):
        for meth in ("recent errors", "ACI"):
            g = I[(I.method == meth) & (I.level == lev)].groupby("site")[["coverage", "width"]].median()
            L.append(f"{int(lev * 100)}\\% & {meth} & " + " & ".join(f"{g.loc[s].coverage:.2f} ({g.loc[s].width:.1f})" for s, _ in SITES) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\textit{80\% level: PICP / Winkler score / pinball loss}}\\")
    for meth, lab in [("Twin, ACI", "Twin, ACI"), ("Twin, recent errors", "Twin, recent errors"), ("Quantile LightGBM", "Quantile LightGBM"), ("CQR (split)", "CQR (split)"), ("CQR + ACI", "CQR + ACI")]:
        g = I[I.method == meth].groupby("site")[["coverage", "winkler", "pinball"]].median()
        L.append(f"80\\% & {lab} & " + " & ".join(f"{g.loc[s].coverage:.2f} / {g.loc[s].winkler:.1f} / {g.loc[s].pinball:.2f}" for s, _ in SITES) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    crps = I[I.method == "Twin CRPS"].groupby("site").pinball.median()
    txt = "\n".join(L).replace("CRPS_VALUES", ", ".join(f"{crps.loc[s]:.2f}" for s, _ in SITES) + r"\% of nameplate in Australia, Hong Kong and Brazil")
    open(f"{J}/tab_intervals.tex", "w").write(txt)
    print(I.groupby(["method", "level", "site"])[["coverage", "width", "winkler", "pinball"]].median().round(3).to_string())
    print(C.groupby(["method", "bin", "site"]).coverage.agg(["median", "min", "max"]).round(3).to_string())
    a = I[(I.method == "ACI") & (I.level == 0.8)]; print("ACI 80 range", round(float(a.coverage.min()), 3), round(float(a.coverage.max()), 3), "within 2pt", int(((a.coverage - 0.8).abs() <= 0.02).sum()), len(a))
    a = I[(I.method == "recent errors") & (I.level == 0.8)]; print("recent below 0.8:", int((a.coverage < 0.8).sum()), len(a))
# ------------------------------------------------------------------ alerts (E8)
if "alerts" in which:
    A = pd.read_csv(f"{G}/alerts_v10.csv")
    fa = A[A.fault == "none"].groupby(["model", "site"]).false_per_month.median().unstack()
    det = A[A.fault != "none"].groupby(["model", "fault", "size"]).agg(rate=("detected", "mean"), delay=("delay", "median")).unstack(["fault"])
    print(fa.round(2).to_string()); print(det.round(2).to_string())
    print(A[A.fault != "none"].groupby(["model", "fault", "size", "site"]).detected.mean().unstack().round(2).to_string())
    L = [r"""\begin{table}[!t]
\caption{Power alerts on injected losses (all 67 systems, six onsets each): detection rate within 30 days and median delay (days) of the alert rule applied to the frozen model and, for comparison, to the self-tuned model; false alarms per month on the unfaulted test periods (median over systems).}
\label{tab:alerts}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Frozen model} & \multicolumn{2}{c}{Self-tuned model} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Injected loss & detected & delay (d) & detected & delay (d) \\
\midrule"""]
    for kind in ("step", "ramp"):
        for size in (0.1, 0.2, 0.3, 0.5):
            cells = []
            for m in ("frozen model", "self-tuned model"):
                g = A[(A.model == m) & (A.fault == kind) & (A["size"] == size)]
                cells += [f"{g.detected.mean() * 100:.0f}\\%", f1(g.delay.median())]
            L.append(f"{kind.capitalize()} $-{int(size * 100)}$\\% & " + " & ".join(cells) + r" \\")
    fz = A[A.fault == "none"].groupby("model").false_per_month.median()
    L.append(r"\midrule")
    L.append(f"False alarms per month & \\multicolumn{{2}}{{c}}{{{fz['frozen model']:.2f}}} & \\multicolumn{{2}}{{c}}{{{fz['self-tuned model']:.2f}}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{J}/tab_alerts.tex", "w").write("\n".join(L))
print("tables:", which)
'''

# ====================================================================================================
# hkust_work/hkust_build.py
# ====================================================================================================
FILES['hkust_work/hkust_build.py'] = r'''
"""Build an hourly, quality-audited HKUST table (weather + 60 stations) for the cross-site experiments.
usage: python3 -I hkust_build.py <Time series dataset dir> <stations.csv> <out dir>"""
import sys, os, glob, json
import numpy as np, pandas as pd

root, meta_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
met = os.path.join(root, "Meteorological dataset")
audit = {}

def load_met(folder, col_map):
    frames = []
    for f in sorted(glob.glob(os.path.join(met, folder, "*.csv"))):
        d = pd.read_csv(f, dtype=str)
        d.columns = [c.strip() for c in d.columns]
        d["Time"] = pd.to_datetime(d["Time"], format="mixed", errors="coerce")
        for c in d.columns[1:]: d[c] = pd.to_numeric(d[c], errors="coerce")
        frames.append(d.dropna(subset=["Time"]).set_index("Time")[list(col_map)].rename(columns=col_map))
    return pd.concat(frames).sort_index()

wx = pd.concat([load_met("Irradiance", {"Irradiance (W/m2)": "ghi"}), load_met("Temperature", {"Temp (Degree Celsius)": "temp"}),
                load_met("Relative Humidity", {"RH (%)": "rh"}), load_met("Wind", {"Wind Speed (m/s)": "wind"})], axis=1)
wx = wx[~wx.index.duplicated()]
full = pd.date_range("2021-01-01", "2023-12-31 23:59", freq="1min")
audit["weather_minutes_expected"] = len(full)
audit["weather_missing_pct"] = {c: round(float(wx[c].reindex(full).isna().mean() * 100), 2) for c in wx}
audit["ghi_max"] = float(wx.ghi.max()); audit["ghi_min"] = float(wx.ghi.min())
night = wx.ghi[(wx.index.hour >= 0) & (wx.index.hour < 4)]
audit["ghi_night_median"] = float(night.median())
audit["temp_range"] = [float(wx.temp.min()), float(wx.temp.max())]; audit["rh_max"] = float(wx.rh.max())
# cleaning: physical limits, and remove the night-time offset of the pyranometer
wx.loc[~wx.ghi.between(-20, 1500), "ghi"] = np.nan
wx["ghi"] = (wx.ghi - audit["ghi_night_median"]).clip(lower=0)
wx.loc[~wx.temp.between(-5, 45), "temp"] = np.nan
wx["rh"] = wx.rh.clip(0, 100)
wx.loc[~wx.wind.between(0, 60), "wind"] = np.nan
cnt = wx.ghi.resample("1h").count()
wh = wx.resample("1h").mean()
wh.loc[cnt < 45, :] = np.nan                     # an hour needs at least 45 valid minutes
audit["weather_hours_valid_pct"] = round(float(wh.ghi.notna().mean() * 100), 2)

meta = pd.read_csv(meta_csv)
power, st_audit = {}, []
for _, r in meta.iterrows():
    d = pd.read_csv(r.file, dtype=str)
    d["Time"] = pd.to_datetime(d["Time"], errors="coerce")
    e = pd.to_numeric(d["generation(kWh)"], errors="coerce"); p = pd.to_numeric(d["power(W)"], errors="coerce")
    s = pd.DataFrame({"e": e.values, "p": p.values}, index=d["Time"]).dropna(how="all")
    s = s[~s.index.duplicated()].sort_index()
    step = s.index.to_series().diff().median()
    # energy per interval -> hourly mean power (kW); interval energy is assigned to the interval it ends
    e_h = s.e.clip(lower=0).resample("1h", label="left", closed="right").sum(min_count=1)
    n_h = s.e.resample("1h", label="left", closed="right").count()
    need = int(round(pd.Timedelta("1h") / step))
    e_h = e_h.where(n_h >= need)
    kw = float(r.kw)
    spikes = int((e_h > 1.2 * kw).sum())
    e_h = e_h.where(e_h <= 1.2 * kw)
    power[r.id] = e_h / kw                         # hourly mean power normalized by nameplate
    st_audit.append(dict(id=r.id, kw=kw, step_min=step.total_seconds() / 60, start=str(s.index.min()), end=str(s.index.max()),
                         spikes=spikes, valid_hours=int(e_h.notna().sum())))
P = pd.DataFrame(power)
# time alignment: compare station output with irradiance at lags -1, 0, +1 h
lag = {}
for k in [-1, 0, 1]:
    c = [P[c].corr(wh.ghi.shift(k)) for c in P.columns]
    lag[k] = float(np.nanmedian(c))
audit["median_corr_by_lag_h"] = lag
best = max(lag, key=lag.get); audit["applied_lag_h"] = best
wh = wh.shift(best)
st = pd.DataFrame(st_audit)
# outages: daylight hours with GHI > 400 W/m2 and output < 2% of nameplate
day = wh.ghi > 400
st["outage_hours"] = [int(((P[c] < 0.02) & day).sum()) for c in P.columns]
for c in P.columns: P.loc[(P[c] < 0.02) & day, c] = np.nan
st["corr_ghi"] = [float(P[c].corr(wh.ghi)) for c in P.columns]
st.to_csv(os.path.join(out, "station_audit.csv"), index=False)
wh.to_pickle(os.path.join(out, "weather_hourly.pkl")); P.to_pickle(os.path.join(out, "power_hourly.pkl"))
json.dump(audit, open(os.path.join(out, "audit.json"), "w"), indent=1)
print(json.dumps(audit, indent=1)); print(st.describe().round(3).to_string()); print(st.sort_values("corr_ghi").head(8).to_string())
'''

# ====================================================================================================
# hkust_work/parse_meta.py
# ====================================================================================================
FILES['hkust_work/parse_meta.py'] = r'''
"""Parse the HKUST Brick metadata into a station table and match it to the CSV files."""
import sys, re, os, glob
import pandas as pd

ttl, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(ttl, encoding="utf-8").read()
rows = []
# the published .ttl is not valid Turtle (rdflib rejects it), so the station blocks are read with patterns
for m in re.finditer(r"pvsystem:(\S+)\s+a\s+brick:PV_Generation_System\s*;(.*?)(?=\n\s*pvsystem:\S+\s+a\s+brick:|\Z)", txt, re.S):
    sid, body = m.group(1), m.group(2)
    def f(pat):
        mm = re.search(pat, body, re.S); return mm.group(1).strip() if mm else None
    rows.append(dict(id=sid, location=f(r'hasLocation\s*\[\s*brick:value\s*"([^"]*)"'),
                     kw=f(r'ratedPowerOutput\s*\[.*?brick:value\s*([0-9.]+)'),
                     azimuth=f(r'ext:azimuth\s*\[\s*brick:value\s*"([^"]*)"'), tilt=f(r'ext:tiltAngle\s*\[\s*brick:value\s*"([^"]*)"'),
                     connected=f(r'connectionDate\s*\[\s*brick:value\s*"([^"]*)"'), contractor=f(r'contractor\s*\[\s*brick:value\s*"([^"]*)"'),
                     altitude=f(r'ext:altitude\s*\[.*?brick:value\s*([0-9.]+)'), lat=f(r'latitude\s*([0-9.]+)'), lon=f(r'longitude\s*([0-9.]+)')))
meta = pd.DataFrame(rows)

norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
files = {}
for f in glob.glob(os.path.join(root, "PV generation dataset", "**", "Site level dataset", "*.csv"), recursive=True):
    files[norm(os.path.basename(f)[:-4])] = f
meta["key"] = meta["id"].map(norm)
meta["file"] = meta["key"].map(files)
# fuzzy fallback: keys that differ only by small tokens
for i, r in meta[meta.file.isna()].iterrows():
    cands = [k for k in files if k.startswith(r.key[:8])]
    if len(cands) == 1: meta.at[i, "file"] = files[cands[0]]
meta["optimizer"] = meta["file"].fillna("").str.contains("with panel level optimizer")
meta.to_csv(out, index=False)
print(meta[["id", "kw", "azimuth", "tilt", "connected", "optimizer"]].to_string())
print("matched files:", meta.file.notna().sum(), "of", len(meta), "| csv files:", len(files))
print("unmatched files:", sorted(set(files) - set(meta["file"].dropna().map(lambda f: norm(os.path.basename(f)[:-4])))))
'''

# ====================================================================================================
# journal/Supplementary_Table_S1_selected_settings.csv
# ====================================================================================================
FILES['journal/Supplementary_Table_S1_selected_settings.csv'] = r'''
site,system,tuner,source,delta,w,tau
DKASC,A1,hour-of-day 14 d,NASA POWER,5%,14 d,0.3
DKASC,A2,global 7 d,NASA POWER,5%,14 d,0.3
DKASC,A3,global 7 d,NASA POWER,5%,14 d,0.3
DKASC,A4,hour-of-day 14 d,NASA POWER,5%,14 d,0.3
DKASC,A5,hour-of-day 14 d,NASA POWER,5%,14 d,0.3
HKUST,CYT__Station_1_,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,CYT__Station_2_,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Indoor_Sport_Center,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,LSK_North,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,LSK_South,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ1,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,SQ10,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,SQ16,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ17,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ2,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,SQ3,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,SQ4,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,SQ567,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ9,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ_Apartment13_24,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ_Apartment1_12,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ_Apartment25_36,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ_Apartment37_48,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,SQ_Block_R,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,SQ_Block_S,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,UG_Hall2_2F,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,UG_Hall2_RF,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,UG_Hall3,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,UG_Hall4,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,UG_Hall6,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,UG_Hall7,hour-of-day 14 d,NASA POWER,5%,28 d,0.95
HKUST,Wong_Check_She_Research_Centre,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Zone_A1,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Zone_A2,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Zone_A4,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Zone_A5,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Zone_A6,global 7 d,NASA POWER,5%,28 d,0.95
HKUST,Zone_A7,global 7 d,NASA POWER,5%,28 d,0.95
BR-PVGen,PS_001,hour-of-day 14 d,--,--,--,--
BR-PVGen,PS_002,global 7 d,--,--,--,--
BR-PVGen,PS_003,global 7 d,--,--,--,--
BR-PVGen,PS_004,hour-of-day 14 d,--,--,--,--
BR-PVGen,PS_006,hour-of-day 14 d,--,--,--,--
BR-PVGen,PS_007,global 7 d,--,--,--,--
BR-PVGen,PS_008,global 7 d,--,--,--,--
BR-PVGen,PS_009,global 7 d,--,--,--,--
BR-PVGen,PS_010,hour-of-day 14 d,--,--,--,--
BR-PVGen,PS_011,hour-of-day 14 d,--,--,--,--
BR-PVGen,PS_013,global 7 d,--,--,--,--
BR-PVGen,PS_017,global 7 d,--,--,--,--
BR-PVGen,PS_018,global 7 d,--,--,--,--
BR-PVGen,PS_019,global 7 d,--,--,--,--
BR-PVGen,PS_020,global 7 d,--,--,--,--
BR-PVGen,PS_022,global 7 d,--,--,--,--
BR-PVGen,PS_023,global 7 d,--,--,--,--
BR-PVGen,PS_024,global 7 d,--,--,--,--
BR-PVGen,PS_025,global 7 d,--,--,--,--
BR-PVGen,PS_026,global 7 d,--,--,--,--
BR-PVGen,PS_027,global 7 d,--,--,--,--
BR-PVGen,PS_028,global 7 d,--,--,--,--
BR-PVGen,PS_030,global 7 d,--,--,--,--
BR-PVGen,PS_031,global 7 d,--,--,--,--
BR-PVGen,PS_032,global 7 d,--,--,--,--
BR-PVGen,PS_033,global 7 d,--,--,--,--
BR-PVGen,PS_034,global 7 d,--,--,--,--
BR-PVGen,PS_035,global 7 d,--,--,--,--
BR-PVGen,PS_038,global 7 d,--,--,--,--
'''

# ====================================================================================================
# journal/abstract.tex
# ====================================================================================================
FILES['journal/abstract.tex'] = r'''
Rooftop photovoltaic (PV) systems are spreading fastest where monitoring is weakest: histories are short, irradiance sensors are often missing, and installed ones drift or fail. This paper presents a self-tuning, physics-informed digital twin for them and tests which sensor errors it absorbs unaided. A physics core gives the expected power from metadata, a physics-residual Extra Trees learner chosen on validation data corrects it, an hourly factor from the measured power keeps it up to date, adaptive conformal inference sets the intervals, and numerical weather prediction (NWP) extends it to 24~h ahead. A sensor-health layer repairs, recalibrates and fuses a faulty pyranometer with online weather. On 67 systems in Australia, Hong Kong and Brazil, the self-tuned physics core predicted monthly energy within a median 0.5--1.1\% without training data. With one year of data, the twin reached a median hourly nMAE of 0.9, 3.2 and 4.7\% of nameplate, its 80\% intervals covered 79--80\% of hours, and Diebold--Mariano tests found it more accurate than all eight baselines in Australia and than six or seven of them elsewhere. Self-tuning alone absorbed offsets, drift and soiling of the pyranometer. The sensor-health layer was needed only for errors that change from hour to hour: it about halved the hourly error under heavy noise and cut it from 9.2 to 2.9\% during a real station failure, at a cost of 0.2--1.3 points with a healthy sensor. With causal NWP at one site, the 1-, 6- and 24-h forecasts had an nMAE of 2.7, 4.1 and 4.5\%.
'''

# ====================================================================================================
# journal/body_front.tex
# ====================================================================================================
FILES['journal/body_front.tex'] = r'''
\shorttitle{Self-tuning physics-informed digital twin for PV power prediction under sensor faults}
\shortauthors{Anonymous et al.}

\begin{document}
\let\WriteBookmarks\relax
\def\floatpagepagefraction{1}
\def\textpagefraction{.001}

\title [mode = title]{Self-tuning physics-informed digital twin for photovoltaic power prediction under sensor faults}

\author[1]{Anonymous Author}
\cormark[1]
\ead{}
\credit{Conceptualization, Methodology, Supervision, Writing -- review \& editing}

\author[1]{Anonymous Author}
\ead{}
\credit{Software, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft}

\author[1]{Anonymous Author}
\ead{}
\credit{Validation, Writing -- review \& editing}

\affiliation[1]{organization={Anonymous Institution},
    city={},
    country={}}

\cortext[1]{Corresponding author}

\begin{abstract}
ABSTRACT
\end{abstract}

\begin{graphicalabstract}
\includegraphics[width=\linewidth]{figures/graphical_abstract.pdf}
\end{graphicalabstract}

\begin{highlights}
HIGHLIGHTS
\end{highlights}

\begin{keywords}
Digital twin \sep photovoltaic power prediction \sep sensor fault tolerance \sep physics-informed machine learning \sep online learning \sep adaptive conformal inference \sep solar forecasting
\end{keywords}

\maketitle
'''

# ====================================================================================================
# journal/end_matter.tex
# ====================================================================================================
FILES['journal/end_matter.tex'] = r'''
\printcredits

\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Data availability}
All datasets are public~\cite{dkasc,lin2025,dejesus2026,esmap,openmeteo,nasapower,openmeteoprev}. The supplementary material lists the selected operating settings of every system and every excluded system with its reason. The code (one script per table and figure, with fixed seeds), the split and exclusion manifests, a causality test and the web twin are provided with the submission and will be deposited in a public repository with a DOI.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
During the preparation of this work the authors used generative AI tools to assist with writing and debugging analysis code, drafting and editing text, and checking references and numerical consistency. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article.

\section*{Funding}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\section*{Acknowledgements}
The authors thank the Desert Knowledge Australia Solar Centre for the DKASC data; Lin \textit{et al.} for the Hong Kong rooftop dataset; de Jesus \textit{et al.} for BR-PVGen; the World Bank and ESMAP, with NUST, UET Lahore, MUET, NED UET and BUET Khuzdar as station hosts, for the Pakistan solar measurements; the NASA Langley Research Center POWER Project, funded through the NASA Earth Science/Applied Science Program; and Open-Meteo for historical weather data and forecasts (CC~BY~4.0).


\bibliographystyle{elsarticle-num}
\bibliography{refs}

\vskip3pt
\section*{Vitae}
\bio{figures/photo_placeholder.png}
\textbf{Anonymous Author} is with the Anonymous Institution. [Biography to be completed: degrees, current position and research interests, maximum 100 words.]
\endbio

\bio{figures/photo_placeholder.png}
\textbf{Anonymous Author} is an Electrical Engineering student in the Anonymous Institution. His work spans hardware, software, machine learning and communications, with a focus on bridging engineering theory and practical hardware--software implementation. His research interests include photovoltaic power prediction, digital twins, smart metering and data-driven monitoring of energy systems.
\endbio

\bio{figures/photo_placeholder.png}
\textbf{Anonymous Author} is with the Anonymous Institution. [Biography to be completed: degrees, current position and research interests, maximum 100 words.]
\endbio

\end{document}
'''

# ====================================================================================================
# journal/highlights.tex
# ====================================================================================================
FILES['journal/highlights.tex'] = r'''
\item Self-tuned physics core predicts monthly PV energy within 0.5-1.1\% untrained
\item Diebold-Mariano tests on 67 systems: twin beats all baselines in Australia
\item Self-tuning alone absorbs pyranometer offsets, drift and soiling
\item Sensor-health layer halves noise errors; real fault: nRMSE 9.2\% to 2.9\%
\item With causal weather forecasts, nMAE is 2.7-4.5\% from 1 to 24 h at one site
'''

# ====================================================================================================
# journal/highlights.txt
# ====================================================================================================
FILES['journal/highlights.txt'] = r'''
Self-tuned physics core predicts monthly PV energy within 0.5-1.1% untrained
Diebold-Mariano tests on 67 systems: twin beats all baselines in Australia
Self-tuning alone absorbs pyranometer offsets, drift and soiling
Sensor-health layer halves noise errors; real fault: nRMSE 9.2% to 2.9%
With causal weather forecasts, nMAE is 2.7-4.5% from 1 to 24 h at one site
'''

# ====================================================================================================
# journal/main_v9_cas.tex
# ====================================================================================================
FILES['journal/main_v9_cas.tex'] = r'''
\documentclass[a4paper,fleqn]{cas-dc}
% double-column journal template.
\usepackage[numbers,sort&compress]{natbib}
% The CAS class uses the STIX/Charis fonts when installed (e.g. on Overleaf); otherwise fall back to Times/Helvetica/Courier.
\IfFileExists{charis.sty}{}{\usepackage{mathptmx}\usepackage[scaled=.92]{helvet}\usepackage{courier}}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{makecell}
\usepackage{array}
\usepackage{siunitx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,fit,backgrounds,calc}
\usepackage{xurl}
\sisetup{detect-all}
\renewcommand{\topfraction}{.9}\renewcommand{\dbltopfraction}{.9}\renewcommand{\textfraction}{.07}\renewcommand{\floatpagefraction}{.75}\renewcommand{\dblfloatpagefraction}{.75}
\setcounter{topnumber}{3}\setcounter{dbltopnumber}{3}\setcounter{totalnumber}{5}

\shorttitle{Self-tuning physics-informed digital twin for PV power prediction}
\shortauthors{Anonymous et al.}

\begin{document}
\let\WriteBookmarks\relax
\def\floatpagepagefraction{1}
\def\textpagefraction{.001}

\title [mode = title]{A self-tuning physics-informed digital twin for photovoltaic power prediction}

\author[1]{Anonymous Author}
\cormark[1]
\ead{}
\credit{Conceptualization, Methodology, Supervision, Writing -- review \& editing}

\author[1]{Anonymous Author}
\ead{}
\credit{Software, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft}

\author[1]{Anonymous Author}
\ead{}
\credit{Validation, Writing -- review \& editing}
% TODO: add ORCIDs as \author[1]{Name}[orcid=XXXX-XXXX-XXXX-XXXX]; add Dr. Jameel if he is a co-author; confirm CRediT roles

\affiliation[1]{organization={Anonymous Institution},
    city={},
    country={}}

\cortext[1]{Corresponding author}

\begin{abstract}
Rooftop photovoltaic (PV) systems spread fastest where monitoring is weakest: little history, often no irradiance sensor, and sensors that drift or fail. We present a self-tuning, physics-informed digital twin that predicts their power. A physics core gives the expected power from system metadata; a stacked ensemble of physics-residual and data-driven learners corrects it; hourly self-tuning adapts it to the measured power, with adaptive intervals; numerical weather prediction (NWP) extends it to 24~h ahead; a sensor-health layer recalibrates, repairs and fuses a faulty pyranometer with online weather; and a sensor-free module estimates degradation. On 67 systems in Australia, Hong Kong and Brazil, the twin predicted hourly power with median mean absolute errors of 0.9, 3.2 and 4.5\% of nameplate, and daily and monthly energy within 1.2--5.5\% and 0.2--1.1\%; self-tuning improved the energy error on all 67 systems, errors were 1.3--2.6\% in seven of eight test years, and adaptive 80\% intervals covered 79--80\% of hours. With causal NWP, the 1-, 6- and 24-h forecast errors were 2.7, 4.1 and 4.5\%, up to 37\% better than persistence. Under heavy sensor noise, the error was 9.4\%, against 23.1\% on the raw sensor and 10.9\% for a baseline with the same online weather; on a real station fault it cut the hourly error from 9.0 to 3.4\%. For Pakistan, where no measured PV power is public, nine ground stations show climates like the Australian and Brazilian sites, and a semi-synthetic test with simulated power predicted monthly energy within 1.5\%.
\end{abstract}

\begin{graphicalabstract}
\includegraphics[width=\linewidth]{figures/graphical_abstract.pdf}
\end{graphicalabstract}

\begin{highlights}
\item Physics-informed, self-tuning digital twin predicts PV power from now to 24 h ahead
\item Monthly energy predicted within 0.2-1.1\% on 67 systems in three climates
\item With weather forecasts, mean absolute error is 2.7-4.5\% of nameplate up to 24 h
\item On a real station fault, the sensor-health layer cut hourly error from 9.0 to 3.4\%
\item Sensor-free degradation and remaining-life estimates avoid pyranometer drift bias
\end{highlights}

\begin{keywords}
Digital twin \sep photovoltaic power prediction \sep solar forecasting \sep physics-informed machine learning \sep online learning \sep sensor fault tolerance \sep prediction intervals
\end{keywords}

\maketitle

\section{Introduction}
\label{sec:intro}
Accurate prediction of photovoltaic (PV) power is the basis of almost every operational decision around a PV system: scheduling loads and batteries, trading or self-consuming the energy, and recognizing when a system produces less than it should. The need grows fastest where monitoring is weakest. Pakistan imported about 17~GW of solar modules in 2024, twice the year before, and most of them went onto rooftops outside any formal plan~\cite{ember2025}; distributed solar may have supplied 27\% of the country's electricity in 2025, largely unseen by the grid operator~\cite{pvmag2026}. Since February 2026, new prosumers there sell surplus energy at about PKR~8 per kWh while buying at up to PKR~48 per kWh~\cite{nepra2026netbilling,nepra2026tariff}, so knowing how much a system will produce in the coming hours has direct value: it tells the owner when to run loads so that the energy is used on site.

Predicting the power of such systems is harder than predicting the power of a monitored plant. A digital twin of a PV system relates weather to power~\cite{dimitrievska2021}, but most published models are trained and tested at one site with years of data, whereas a new rooftop has days. Most rooftops have no irradiance sensor, so the model must run on online weather; where a sensor exists, it gets soiled, loses calibration and drifts, and every such error flows into the prediction~\cite{jordan2018}. A model trained once also goes out of date as shading, soiling and the modules themselves change.

Earlier work has addressed parts of this problem. Transfer learning and physics-informed models forecast new plants with little data~\cite{wan2026,bak2025}; satellite weather~\cite{vangompel2022} and neighbouring systems~\cite{leloux2014,alcaniz2022} replace on-site sensors; and a reference-aware twin checks the irradiance sensor before it is used~\cite{guneser2027}. What is still missing is a single prediction model that starts at any site from metadata, predicts the current power and the power up to a day ahead with calibrated uncertainty, stays reliable when its sensor is noisy, faulty or absent, keeps itself up to date, and is evaluated on many real systems in different climates.

Predicting the power that a system is producing now is useful even when the power is metered. The prediction is the expected power against which losses from faults, soiling or shading are detected; it fills gaps when the logger or the meter fails; it is the reference for performance guarantees and for the long-term degradation of the system; and, issued ahead, it is the forecast on which loads and batteries are scheduled. A digital twin therefore has to provide the expected power now and ahead, and it has to remain trustworthy when its own inputs are not.

This paper presents such a digital twin. Its novelty does not lie in a new learning algorithm; it lies in how known components are combined so that each covers a failure mode of the others, and in evaluating the combination at a scale and under conditions that single-site studies do not reach. The physics core covers the cold start; the learned correction covers site effects that physics cannot know; self-tuning covers slow change; online weather covers the faulty or missing sensor and provides a drift-free reference for degradation; and NWP covers the future. Its contributions are:
\begin{enumerate}
\item A physics-informed digital twin for PV power prediction in which a physics core, a stacked ensemble of physics-residual and data-driven learners, and an hourly self-tuning step yield the current power with adaptive prediction intervals; a forecasting layer extends the prediction to 1--24~h ahead with numerical weather prediction (NWP).
\item A sensor-health layer that recalibrates, repairs and fuses an unreliable pyranometer with online weather and switches to a noise-robust model when the sensor degrades, together with a sensor-free estimate of degradation and remaining useful life, demonstrated on a decade of data from four arrays.
\item An evaluation on 67 real systems in three climates, at hourly, daily and monthly resolution, against statistical, machine-learning and deep-learning baselines, with strictly causal NWP forecasts, paired significance tests and robustness tests under realistic sensor noise and faults.
\item A case study for Pakistan, where no PV power data are public, combining a climate comparison and an online-weather check against all nine national ground stations with a semi-synthetic test of the sensor-free twin.
\end{enumerate}

Section~\ref{sec:related} reviews related work, Section~\ref{sec:twin} describes the twin, Section~\ref{sec:data} the data and evaluation, Section~\ref{sec:results} the results, and Section~\ref{sec:discussion} discusses deployment and limitations. Table~\ref{tab:nomen} lists the abbreviations and symbols.

\begin{table*}[!t]
\caption{Abbreviations and main symbols.}
\label{tab:nomen}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}p{4.9cm}>{\raggedright\arraybackslash}p{1.3cm}>{\raggedright\arraybackslash}p{4.9cm}}
\toprule
DKASC & Desert Knowledge Australia Solar Centre & $y_t$ & measured power, fraction of nameplate \\
GHI & global horizontal irradiance & $y^{\mathrm{ph}}_t$ & physics-based expected power \\
MLP & multilayer perceptron & $y^{\mathrm{cs}}_t$ & expected power under clear sky \\
NI & noise injection (training) & $\hat y_t$ & twin prediction of the power \\
nMAE & mean absolute error, \% of nameplate & $G_t$ & plane-of-array irradiance \\
nRMSE & RMSE, \% of nameplate & $k$ & first-week scale factor \\
NWP & numerical weather prediction & $c_t$ & self-tuning factor \\
PLR & performance loss rate (\%/year) & $k_t$, $\kappa_t$ & clearness index; clear-sky index of power \\
RUL & remaining useful life & $h$ & forecast horizon (h) \\
SNR & signal-to-noise ratio (dB) & $w_t$, $\tau$ & sensor weight; switching threshold \\
SOH & state of health & $\delta$, $w$ & recalibration threshold and window \\
\bottomrule
\end{tabular}
\end{table*}

\section{Related work}
\label{sec:related}
\textit{Prediction and transfer.} Public datasets that pair PV power with on-site weather are few~\cite{yao2021,lin2025,dejesus2026}, and most estimation and forecasting studies train and test at one site. DKASC in Alice Springs is the most widely used benchmark: Song \textit{et al.}~\cite{song2025} combined attention-enhanced recurrent networks with natural gradient boosting for probabilistic 5-min-ahead forecasts on three of its arrays, Jiang \textit{et al.}~\cite{jiang2025} proposed a weather-conditioned attention network for day-ahead forecasts, and Bak \textit{et al.}~\cite{bak2025} transferred a transformer trained on DKASC to other continents. PhysTrans~\cite{wan2026} paired a clear-sky constraint with satellite images to forecast new plants with little or no local data. Gradient boosting~\cite{ke2017,chen2016,prokhorenkova2018}, randomized trees~\cite{breiman2001,geurts2006} and recurrent or attention-based networks~\cite{hochreiter1997,vaswani2017} are the usual learners.

\textit{Digital twins and uncertainty.} Digital twins of PV systems are still at an early stage: a recent systematic review found only 61 peer-reviewed studies~\cite{elnosh2025}, and other reviews name data fusion as the key enabling technology~\cite{yuan2024,angelova2024}. For uncertainty, conformal prediction turns point forecasts of PV power into intervals with coverage guarantees~\cite{renkema2024sea,renkema2024epsr}; these studies calibrate on a fixed period, whereas a twin in operation needs intervals that stay calibrated under drift, which adaptive conformal inference provides~\cite{gibbs2021}.

\textit{Monitoring without reliable sensors.} Van Gompel \textit{et al.}~\cite{vangompel2022} diagnosed simulated faults from satellite weather and inverter data. Performance-to-peers~\cite{leloux2014} and peer-system methods~\cite{alcaniz2022} replace the irradiance sensor with neighbouring systems, which an isolated rooftop does not have. G\"une\c{s}er and G\"ultekin~\cite{guneser2027} showed that irradiance quality control should precede twin deployment and added a peer-referenced fallback. Robustness to input noise is usually obtained by training with noise, which acts as a regularizer~\cite{bishop1995}. Long-term performance loss is commonly estimated with the year-on-year method~\cite{jordan2018}, which itself relies on a stable irradiance reference.

Table~\ref{tab:related} summarizes how the present work differs from the closest studies.

\begin{table*}[!t]
\caption{Scope of closely related studies (\checkmark: main focus; $\circ$: partly addressed; --: outside the study's scope).}
\label{tab:related}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Study & \makecell{Works without\\on-site sensor} & \makecell{New site,\\little data} & \makecell{Fore-\\casting} & \makecell{Prediction\\intervals} & \makecell{Sensor faults\\and noise} & \makecell{Self-\\tuning} & \makecell{Several\\climates} \\
\midrule
Van Gompel \textit{et al.}~\cite{vangompel2022} & \checkmark & -- & -- & -- & -- & -- & -- \\
Song \textit{et al.}~\cite{song2025} & -- & -- & \checkmark & \checkmark & -- & -- & -- \\
Bak \textit{et al.}~\cite{bak2025} & -- & \checkmark & \checkmark & -- & -- & -- & \checkmark \\
PhysTrans~\cite{wan2026} & \checkmark & \checkmark & \checkmark & -- & -- & -- & \checkmark \\
G\"une\c{s}er and G\"ultekin~\cite{guneser2027} & $\circ$ & -- & -- & -- & \checkmark & -- & -- \\
This work & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark \\
\bottomrule
\end{tabular}}
\end{table*}

\section{Digital twin}
\label{sec:twin}
Fig.~\ref{fig:arch} shows the twin. It accepts live or logged sensor data, online weather for any latitude and longitude (Open-Meteo~\cite{openmeteo} or NASA POWER~\cite{nasapower}), NWP forecasts and the inverter power. For each system it produces the predicted power now with an 80\% prediction interval, forecasts 1, 6 and 24~h ahead, the state of the irradiance sensor and the model in use, deviation alerts, and the long-term performance loss and remaining useful life. All operations use only data available at the time of prediction.

\begin{figure*}[!t]
\centering
\begin{tikzpicture}[font=\footnotesize, node distance=2.6mm,
  b/.style={draw, rounded corners=1.5pt, align=center, minimum height=6mm, inner sep=2.5pt, text width=#1},
  b/.default=28mm, arr/.style={-{Stealth[length=1.6mm]}, semithick},
  lay/.style={draw=black!35, dashed, rounded corners=2pt, inner sep=2mm}]
\node[b=26mm, fill=blue!6] (s1) {On-site sensors\\(live or logged)};
\node[b=26mm, fill=blue!6, right=2mm of s1] (s2) {Online weather\\(latitude, longitude)};
\node[b=26mm, fill=blue!6, right=2mm of s2] (s3) {Inverter power,\\NWP forecasts};
\node[b=84mm, fill=yellow!15, below=5mm of s2] (sh) {Sensor health: source selection, recalibration, spike/freeze/gap repair, noise-weighted fusion, model switching};
\node[b=84mm, fill=orange!15, below=of sh] (ph) {Physics core: sun position, transposition, cell temperature, expected power};
\node[b=84mm, fill=orange!15, below=of ph] (ml) {Stacked ensemble: physics-residual learners, black box, MLP; first-week scale};
\node[b=84mm, fill=orange!15, below=of ml] (st) {Self-tuning from measured power; adaptive intervals; forecasting layer (1--24 h)};
\node[b=14.6mm, fill=green!10, below=5mm of st.south west, anchor=north west] (f1) {Power now\\P10--P90};
\node[b=14.6mm, fill=green!10, right=1.6mm of f1] (f2) {Forecast\\+1/6/24 h};
\node[b=14.6mm, fill=green!10, right=1.6mm of f2] (f3) {Sensor\\status};
\node[b=14.6mm, fill=green!10, right=1.6mm of f3] (f4) {Alerts,\\event log};
\node[b=14.6mm, fill=green!10, right=1.6mm of f4] (f5) {PLR, SOH,\\RUL};
\node[b=84mm, fill=red!6, below=5mm of f3.south] (ui) {Web dashboard: replay or live operation of every system};
\draw[arr] (s1) -- (sh.north -| s1); \draw[arr] (s2) -- (sh.north -| s2); \draw[arr] (s3.south) -- ++(0,-2.5mm) -| ($(st.east)+(4mm,0)$) -- (st.east);
\draw[arr] (sh) -- (ph); \draw[arr] (ph) -- (ml); \draw[arr] (ml) -- (st);
\foreach \n in {f1,f2,f3,f4,f5} \draw[arr] (st.south -| \n) -- (\n);
\foreach \n in {f1,f2,f3,f4,f5} \draw[arr] (\n) -- (ui.north -| \n);
\begin{scope}[on background layer]
\node[lay, fit=(s1)(s3), label={[font=\footnotesize\itshape]left:Inputs}] {};
\node[lay, fit=(sh)(st), label={[font=\footnotesize\itshape]left:Model}] {};
\node[lay, fit=(f1)(f5), label={[font=\footnotesize\itshape]left:Outputs}] {};
\node[lay, fit=(ui), label={[font=\footnotesize\itshape]left:Service}] {};
\end{scope}
\end{tikzpicture}
\caption{Architecture of the digital twin. The measured power drives the self-tuning, the intervals and the degradation estimate; NWP forecasts feed the forecasting layer. The sensor-health layer passes its estimate of the sensor weight to the model, which selects the clean-trained or the noise-robust ensemble.}
\label{fig:arch}
\end{figure*}

\subsection{Physics core}
pvlib~\cite{holmgren2018} takes GHI, air temperature, wind speed (\SI{1}{m/s} if missing) and the system metadata. It computes the sun position, the Ineichen clear-sky GHI~\cite{ineichen2002}, the diffuse fraction (Erbs model if DHI is not measured), the plane-of-array irradiance $G$ (Hay--Davies model, for fixed, single-axis and dual-axis mounts) and the cell temperature $T_c$ (Sandia model~\cite{king2004}). The expected power, as a fraction of nameplate, is
\begin{equation}
y^{\mathrm{ph}}_t=\frac{G_t}{1000}\left[1+\gamma\,(T_{c,t}-25)\right](1-L),
\label{eq:phys}
\end{equation}
where $\gamma$ is the temperature coefficient of the module technology and $L=0.14$ covers wiring, inverter and mismatch losses. The core needs no training data, so the twin produces a prediction from the first hour of operation. Real systems differ in sensor calibration, DC/AC ratio and true nameplate, so each system receives a scale factor $k$, the median of $y_t/y^{\mathrm{ph}}_t$ over clear, high-sun hours of its first week.

\subsection{Stacked ensemble}
With local data, a learned correction is added to the scaled physics output. The main model is a stacked ensemble of seven learners: four physics-residual models (LightGBM~\cite{ke2017}, CatBoost~\cite{prokhorenkova2018}, XGBoost~\cite{chen2016} and Extra Trees~\cite{geurts2006}) that learn the residual $y_t-y^{\mathrm{ph}}_t$ of Eq.~(\ref{eq:phys}) from the physics features ($y^{\mathrm{ph}}_t$, $G_t$, GHI, $k_t$, diffuse fraction, $T_c$, air temperature, $\cos\theta_z$, angle of incidence) plus clock hour and season; a physics-only hybrid $k[y^{\mathrm{ph}}_t+g(\mathbf{x}_t)]$ without time features, which also serves as the transferable model for new sites; a black-box LightGBM on GHI, $k_t$, temperature, $\cos\theta_z$ and clock hour; and an MLP. Their non-negative weights are fitted by least squares on out-of-fold predictions of the training year (four contiguous folds), so that no information from the test period enters the weights. Seasonal terms are used only when the training data cover a full year. For the noise-robust variant, the learners are trained with noise injection: every training row is duplicated with Gaussian noise on GHI and temperature at a random signal-to-noise ratio between 2 and 20~dB~\cite{bishop1995}. Table~\ref{tab:hyper} lists all settings.

\subsection{Self-tuning and prediction intervals}
In operation, the twin corrects itself every hour from the measured power. The prediction is
\begin{equation}
\hat y_t = c_t\,\hat y^{\mathrm{st}}_t, \qquad c_t = \frac{\sum_{s\in\mathcal{W}_t} y_s}{\sum_{s\in\mathcal{W}_t}\hat y^{\mathrm{st}}_s},
\label{eq:selftune}
\end{equation}
where $\hat y^{\mathrm{st}}_t$ is the output of the static ensemble and $\mathcal{W}_t$ the hours of the past seven days with a prediction above 10\% of nameplate; $c_t$ is limited to 0.7--1.3. A second variant of Eq.~(\ref{eq:selftune}) computes $c_t$ separately for each hour of the day over the past 14 days, which absorbs time-of-day effects such as seasonal shading. The variant is chosen per system on out-of-fold predictions of the last eight weeks of the training year. The learners are also retrained monthly on all data received so far. For deviation alerts the twin compares the measured power with a frozen copy of the model, because a model that adapts continuously would gradually learn faults away.

The 80\% prediction interval is built from the twin's own recent errors. For each hour, the 10th and 90th percentiles of the relative residuals $(y_s-\hat y_s)/\hat y_s$ over the past 14 days (daylight hours) are applied to $\hat y_t$, so that the interval moves with the season and the weather regime. Because recent errors alone tend to under-cover, the miscoverage level is updated online by adaptive conformal inference~\cite{gibbs2021}: after every daylight hour, $\alpha_{t+1}=\alpha_t+\gamma\,(\alpha-e_t)$, where $\alpha=0.2$ is the nominal level, $e_t=1$ if the measured power fell outside the interval and 0 otherwise, and $\gamma=0.005$, and the next interval uses the $\alpha_{t+1}/2$ and $1-\alpha_{t+1}/2$ quantiles. This guarantees that the long-run coverage approaches the nominal level even under distribution shift~\cite{gibbs2021}. The same procedure yields intervals at any other level.

\subsection{Forecasting layer}
At issue time $t$, the twin forecasts the power 1, 6 and 24~h ahead from everything measured up to $t$. The forecasters work on the clear-sky index of power, $\kappa_t=y_t/y^{\mathrm{cs}}_t$, where $y^{\mathrm{cs}}_t$ is the physics core under clear-sky irradiance, so that the daily and seasonal shape is handled by physics and the learners only model clouds and system effects. One forecaster per horizon receives the recent clear-sky indices of power and GHI (last value, lags, 3-h mean and variability), the current power and temperature, the clear-sky power and sun position at the target time, calendar terms, the power of the same hour on the previous day, and the smart-persistence forecast $\kappa_t\,y^{\mathrm{cs}}_{t+h}$. We use LightGBM, CatBoost, Extra Trees and an MLP, stacked as above, and, as a deep-learning alternative, a physics-informed transformer that reads the last 24~h and predicts the correction to smart persistence for all horizons at once. Where NWP is available, the forecast GHI and temperature are passed through the physics core, and the resulting NWP-based power and cloud cover are added as features. Only forecast runs issued before $t$ are used: the run of the previous day for 1 and 6~h and the run of two days before for 24~h, so that no future information can leak in.

\subsection{Sensor-health layer}
Where online weather is available, the twin uses it as an independent reference for the pyranometer. Of Open-Meteo and NASA POWER it keeps the source whose GHI agrees better with the sensor during a clean training period, and it learns the normal ratio $r_0$ between the on-site and online GHI and the normal variance $v_0$ of their mismatch $d_t=s_t-o_t$, where $s_t$ is the sensor value and $o_t=r_0\,o^{\mathrm{raw}}_t$ the scaled online value (for air temperature, an offset replaces the ratio).

\textit{Recalibration and repair.} The ratio between sensor and online GHI is tracked over a trailing window of $w$ days. If it departs from $r_0$ by more than $\delta$, the sensor is rescaled by the ratio of the two, which removes offsets and slow drift while keeping the high-frequency information of the sensor. Hours whose reading exceeds the clear-sky GHI by more than 25\% and by more than \SI{200}{W/m^2} (physically implausible as an hourly mean), with a reading frozen over three daylight hours, or with no reading are replaced by $o_t$; the absolute margin keeps the rule from flagging valid readings at low sun, where the clear-sky ratio is unreliable. The pair $(\delta,w)$ is chosen per site on a validation period, the last eight weeks of the training year with faults injected there, from $\delta\in\{5,10\}\%$ and $w\in\{14,28\}$~days, with ``repair only'' as a further candidate.

\textit{Noise-weighted fusion and model switching.} The trailing 7-day variance of $d_t$ is also tracked; its excess over $v_0$ estimates the sensor noise variance $\hat v_s$, and the model input is the inverse-variance weighted mean
\begin{equation}
\tilde s_t = w_t\,s_t + (1-w_t)\,o_t, \qquad w_t=\frac{v_0}{v_0+\hat v_s}.
\label{eq:fusion}
\end{equation}
By Eq.~(\ref{eq:fusion}), a healthy sensor ($\hat v_s\approx0$, $w_t\approx1$) is used as it is; a noisy one is pulled toward the online value. The weight $w_t$ is also a running estimate of the sensor's condition: while $w_t\geq\tau$, the twin uses the clean-trained stacked ensemble on the fused inputs, and when $w_t<\tau$ it switches to an ensemble of LightGBM and MLP models that receive the online GHI and temperature as extra features and are trained with noise injection. The threshold $\tau$ is selected per site on the validation period with injected noise, from $\{0.3,0.5,0.7,0.8,0.9,0.95\}$ and a soft blend $w_t\hat y^{\mathrm{clean}}_t+(1-w_t)\hat y^{\mathrm{robust}}_t$.

\subsection{Degradation and remaining useful life}
Over the years, the twin tracks a daily performance index, the measured energy of the clear hours of a day divided by the energy that the hybrid model trained on the first year expects. The expected energy is computed from online weather rather than from the on-site pyranometer, because a slowly drifting sensor would add its drift to the apparent degradation. The performance loss rate (PLR) is the median of year-on-year ratios of the index~\cite{jordan2018}, with a 95\% block-bootstrap interval~\cite{kunsch1989}. With the installation year, each bootstrap sample gives a state of health $\mathrm{SOH}=1+\mathrm{PLR}\cdot\mathrm{age}$ and, for a loss, the remaining useful life to 80\% of the initial performance; the twin reports the median and the 10--90\% range and declares a RUL only if at least 95\% of the samples show a loss.

\section{Data and evaluation}
\label{sec:data}
\subsection{Datasets}
Table~\ref{tab:data} lists the data. DKASC in Alice Springs is a hot desert site; we use its 5-min data of 2024--2025, aggregated to hourly values, for the main experiments and its 2015--2025 history (without 2023, which is missing) for degradation. HKUST covers urban rooftops in humid subtropical Hong Kong~\cite{lin2025}, and BR-PVGen utility plants in tropical and subtropical Brazil~\cite{dejesus2026}. The experiments use hourly GHI and air temperature, which every site has. Online weather is the hourly Open-Meteo archive and NASA POWER (CERES satellite irradiance) at each site; BR-PVGen gives plant locations only by state and is therefore not used with online weather. Archived NWP forecasts for DKASC were taken from the Open-Meteo previous-runs archive~\cite{openmeteoprev} (best-match and ECMWF IFS 0.25$^\circ$ models, January 2024 to February 2026). The archive begins in 2024, after the Hong Kong test period (2022), and BR-PVGen gives no exact plant locations, so strictly causal NWP forecasts can be evaluated only at DKASC. We found no public PV power data for Pakistan; for the case study we use 10-min quality-controlled GHI from all nine World Bank ESMAP stations~\cite{esmap}, Islamabad and Bahawalpur (Tier~1, thermopile pyranometers) and Peshawar, Lahore, Multan, Quetta, Khuzdar, Hyderabad and Karachi (Tier~2, rotating shadowband irradiometers), from late 2014 or 2015 to April 2017.

\begin{table*}[!t]
\caption{Datasets, use and main audit findings.}
\label{tab:data}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{4.5cm}>{\raggedright\arraybackslash}p{6.1cm}}
\toprule
Dataset & Systems, period, use & Main audit findings \\
\midrule
DKASC~\cite{dkasc}, Alice Springs (hot desert) & 5 arrays (mono-Si dual-axis tracker, a-Si, CdTe, 2$\times$poly-Si); train 2024, test 2025; 2015--2025 for degradation & Wind channels unusable; GHI spikes to \SI{661657}{W/m^2}; pyranometer drift of $+0.3$ to $+0.5$\%/year \\
HKUST~\cite{lin2025}, Hong Kong (humid subtropical, urban) & 33 of 60 rooftops; train May 2021--Apr.\ 2022, test May 2022--Jan.\ 2023 & Invalid metadata file; GHI 20--40\% below online data until Jan.\ 2023 \\
BR-PVGen~\cite{dejesus2026}, Brazil (tropical, subtropical) & 29 of 51 plants (4--41 inverters each); train Mar.--Dec.\ 2024, test Jan.--Jun.\ 2025 & 13\% of weather missing; 15 plants without temperature; locations only by state \\
ESMAP~\cite{esmap}, Pakistan & GHI at 9 stations; 10-min; 2014/15--2017; case study & 7 Tier~2 stations use rotating shadowband irradiometers \\
Open-Meteo previous runs~\cite{openmeteoprev} & Archived NWP forecasts at DKASC, 2024--Feb.\ 2026; forecasting & ECMWF archive starts March 2024 \\
Open-Meteo~\cite{openmeteo}, NASA POWER~\cite{nasapower} & Hourly weather at all sites except BR-PVGen & --- \\
\bottomrule
\end{tabular}
\end{table*}

Systems with unknown orientation, weak correlation with GHI ($<0.85$) or too few usable hours were excluded. Implausible values, whole-system outages and frozen readings were removed from the training data.

\subsection{Baselines, experiments and metrics}
The baselines are a PVUSA-type regression $y=G(a+bG+cT_a)$~\cite{astm2848}; black-box LightGBM, XGBoost and random forest~\cite{breiman2001} models; an MLP; and four sequence models that see the last 6~h of weather: an LSTM~\cite{hochreiter1997}, a CNN-LSTM, a transformer encoder~\cite{vaswani2017}, and a physics-informed transformer that predicts the residual $y_t-y^{\mathrm{ph}}_t$. Because of their training cost, the sequence models were run on 25 of the 67 systems (all DKASC arrays and ten systems each from HKUST and BR-PVGen). Where online weather exists, a LightGBM and an MLP model receive it as extra input features, so that the twin is not the only model with access to the second source. Forecasts are compared with smart persistence and, at 6 and 24~h, with day-ahead persistence $\hat y_{t+24}=y_t$.

\textit{Tuning budget.} No model, including the learners of the twin, received a hyperparameter search. All tree and neural models were run with fixed settings chosen before the test periods (Table~\ref{tab:hyper}), common defaults from the literature; the only data-driven choices were early stopping and learning-rate decay on a 10\% validation split for the neural and sequence models, and a check of the LightGBM settings on the validation period, which changed the error by less than 0.05 points. The search budget is therefore the same, i.e.\ none, for all models, and the comparisons reflect the model classes at standard settings rather than tuned optima; the settings selected on validation ($\delta$, $w$, $\tau$, self-tuning variant) are operating parameters of the twin, not hyperparameters of a learner.

The robustness tests use the 38 systems with online weather. Gaussian noise is added to the test-period GHI and air temperature and propagated through the physics core; the SNR is defined from the mean square of daylight GHI and from the daylight variance of temperature. We use white noise at 20, 10, 5 and 2~dB and first-order autoregressive noise ($\rho=0.9$ per hour) at 2~dB, since real sensor errors are correlated in time. At 2~dB the noise standard deviation is about 80\% of the root-mean-square GHI, i.e.\ a failing sensor. The fault tests give the test-period GHI a $-15$\% or $+10$\% offset, a drift of $+1$\%/month, spikes ($\times3$ on 2\% of hours), frozen readings (10\% of days) or gaps (20\% of hours).

Accuracy is reported as nRMSE and nMAE in \% of nameplate on daylight test hours, and, because owners and planners act on energy, as the daily and monthly energy error relative to the mean daily or monthly energy. Intervals are assessed by their coverage and mean width. Results are medians over systems; differences are tested with the paired Wilcoxon signed-rank test over systems, and for the five DKASC arrays, which are too few for the test, we report how many arrays improve. Systems at one site share their weather, so they are not independent and the Wilcoxon $p$-values are best read as indicative. For the central accuracy claim we therefore also use a moving-block bootstrap over test days (blocks of seven days, 2000 resamples), which resamples the days jointly for all systems of a site and so keeps their correlation.

\begin{table*}[!t]
\caption{Settings of the twin and the baselines. All values were fixed before the test periods were evaluated; $\delta$, $w$, $\tau$ and the self-tuning variant are selected on the validation period.}
\label{tab:hyper}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}p{10.0cm}}
\toprule
Component & Settings \\
\midrule
Physics core & Erbs decomposition, Hay--Davies transposition, Sandia cell temperature; $L=0.14$; wind \SI{1}{m/s} if missing \\
First-week scale $k$ & median of $y_t/y^{\mathrm{ph}}_t$ over hours with $k_t>0.5$, $\theta_z<70^\circ$ and $y^{\mathrm{ph}}_t>0.1$ \\
Stacked ensemble & physics-residual LightGBM (600 trees, learning rate 0.04), CatBoost (800 iterations, depth 6), XGBoost (600 trees, depth 6), Extra Trees (300 trees, min.\ 3 samples per leaf); physics-only hybrid and black box (LightGBM, 400 trees, learning rate 0.05, 31 leaves); MLP (128--64); non-negative least-squares weights on 4-fold out-of-fold predictions \\
Self-tuning & global factor over 7~d or hour-of-day factor over 14~d (prediction $>10$\% of nameplate), limited to 0.7--1.3; monthly retraining \\
Prediction intervals & quantiles of relative residuals over the trailing 14~d; adaptive conformal update of the level, $\gamma=0.005$ \\
Baselines & XGBoost (400 trees, depth 6); random forest (150 trees); MLP (64--32, early stopping); sequence models: 6-h window, 64 units, AdamW, early stopping, learning-rate decay \\
Noise injection & one noisy copy of every training row, SNR uniform in 2--20~dB \\
Sensor-health layer & reference: Open-Meteo or NASA POWER, lower training mismatch; $\delta\in\{5,10\}\%$, $w\in\{14,28\}$~d or repair only; fusion window 7~d; spike: $>1.25\times$ and $>\SI{200}{W/m^2}$ above clear sky; frozen: zero variance over 3~h; $\tau$ selected on validation \\
Forecasting & per horizon: LightGBM, CatBoost, Extra Trees and MLP, stacked; transformer: 24-h window, 2 layers, 64 units; NWP: previous runs, day $-1$ (1, 6~h) and day $-2$ (24~h) \\
Degradation & daily performance index on clear hours ($k_t>0.6$, $\theta_z<70^\circ$) from online weather; YoY median; block bootstrap of the YoY ratios (blocks of 20, 3000 samples per weather source, both sources pooled); RUL to 80\% SOH \\
\bottomrule
\end{tabular}
\end{table*}

The operating settings selected on validation are, in Australia, NASA POWER as reference, $\delta=5$\%, $w=14$~d and $\tau=0.3$; in Hong Kong, NASA POWER, $\delta=5$\%, $w=28$~d and $\tau=0.95$. The global self-tuning factor was selected for 2 of 5, 24 of 33 and 24 of 29 systems in Australia, Hong Kong and Brazil, and the hour-of-day factor for the others. Supplementary Table~S1 lists the settings of every system.

\section{Results}
\label{sec:results}
\subsection{Prediction accuracy of the twin}
Table~\ref{tab:main} gives the accuracy of the twin with a year of local data. The self-tuned stacked ensemble predicts the hourly power with a median nMAE of 0.89\% of nameplate in Australia, 3.16\% in Hong Kong and 4.45\% in Brazil (nRMSE 1.30, 5.07 and 6.56\%). Aggregated to energy, the errors become small: the daily energy is predicted within 1.2, 5.5 and 3.3\%, and the monthly energy within 0.23, 1.06 and 0.55\%. Self-tuning lowers the hourly nRMSE on 62 of 67 systems and the daily and monthly energy errors on all 67 systems ($p<10^{-8}$ in Hong Kong and Brazil), mainly by removing slow biases from seasonal shading, soiling and the evolving calibration of the sensor. The day-block bootstrap confirms that the gain does not rest on treating systems as independent: the 95\% interval of the median hourly gain is 0.09--0.24 points in Australia, 0.04--0.24 in Hong Kong and 0.74--1.47 in Brazil, all above zero. The monthly error falls most, from 4.5 to 1.1\% in Hong Kong and from 6.3 to 0.6\% in Brazil. Table~\ref{tab:intervals} examines the prediction intervals. Built from the recent errors alone, the 80\% intervals under-cover systematically: their median coverage is 0.73, 0.73 and 0.77, and every one of the 67 systems lies below the nominal level ($p<10^{-9}$ in Hong Kong and Brazil). With the adaptive conformal update, the median coverage is 0.80, 0.80 and 0.79, every system lies within two points of the nominal level (range 0.785--0.800), and the 50, 70 and 90\% intervals are equally well calibrated (0.49--0.50, 0.69--0.70 and 0.90). The price is a wider interval, 4.6, 16.0 and 17.5\% of nameplate at the 80\% level. Calibration and sharpness have to be judged together, so Table~\ref{tab:intervals} also gives the Winkler interval score, which adds to the width a penalty for every miss. A quantile-regression baseline (LightGBM with quantile loss, trained on the same features) is sharp but covers only 50--58\% of hours at the 80\% level; its score is similar to the twin's in Australia and Hong Kong (6.3 against 6.1, 19.5 against 20.1) and much worse in Brazil (37.7 against 24.1), where its training year was incomplete. The update raises the twin's own score by 1--13\% over the uncorrected intervals in exchange for nominal coverage, which owners who act on the interval need. The step size $\gamma=0.005$ follows common practice~\cite{gibbs2021}; values from 0.001 to 0.02 give coverage of 0.78--0.80 and scores within 5\% (Supplementary Table~S4).

The self-tuning factor is limited to 0.7--1.3 so that the twin cannot absorb gross faults. It reached a limit on more than 1\% of the daylight test hours at 11 of 67 systems, which had lost or gained output beyond the band, e.g.\ a Hong Kong rooftop with a long partial outage. A wider band of 0.5--2.0 leaves the median error unchanged at all three sites and improves 9 of these 11 systems; persistent operation at the limit is therefore better flagged as an alert than absorbed by the correction.

\begin{table*}[!t]
\caption{Accuracy of the twin on the test periods with one year of local data: median over systems. Hourly errors in \% of nameplate (daylight hours); daily and monthly errors in \% of the mean daily or monthly energy. Static: stacked ensemble trained once; twin: with self-tuning.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Metric & static & twin & static & twin & static & twin \\
\midrule
Hourly nRMSE & 1.51 & \textbf{1.30} & 5.42 & \textbf{5.07} & 8.48 & \textbf{6.56} \\
Hourly nMAE & 1.00 & \textbf{0.89} & 3.65 & \textbf{3.16} & 5.86 & \textbf{4.45} \\
Daily energy nRMSE & 1.84 & \textbf{1.55} & 8.64 & \textbf{7.51} & 8.83 & \textbf{4.39} \\
Daily energy nMAE & 1.38 & \textbf{1.22} & 6.80 & \textbf{5.48} & 7.22 & \textbf{3.27} \\
Monthly energy nMAE & 0.97 & \textbf{0.23} & 4.53 & \textbf{1.06} & 6.26 & \textbf{0.55} \\
\midrule
80\% interval: coverage & -- & 0.80 & -- & 0.80 & -- & 0.79 \\
80\% interval: width & -- & 4.6 & -- & 16.0 & -- & 17.5 \\
\bottomrule
\end{tabular}
\end{table*}

The accuracy differs between the sites because of the input data rather than the model. In Alice Springs the pyranometer is co-located and well maintained; in Hong Kong it reads 20--40\% below the online data for most of the period and the rooftops are shaded by buildings; in Brazil the plants are located only by state, so the physics core cannot know their exact sun geometry. The hourly error that remains in Hong Kong and Brazil is therefore dominated by cloud-driven irradiance variability within the hour and by these data limitations, while the energy that matters for planning is predicted within about 1\% per month at all three sites.

\begin{table*}[!t]
\caption{Calibration and sharpness of the prediction intervals: median coverage (and width, \% of nameplate) over systems on the test periods, with intervals from recent errors only and with the adaptive conformal update (ACI); last block: coverage / Winkler score at the 80\% level, including a quantile-regression baseline (LightGBM with quantile loss on the same features).}
\label{tab:intervals}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccc}
\toprule
Nominal & Method & Australia (5) & Hong Kong (33) & Brazil (29) \\
\midrule
50\% & recent errors & 0.46 (1.5) & 0.46 (5.9) & 0.48 (7.5) \\
 & ACI & 0.50 (1.6) & 0.50 (6.7) & 0.49 (7.8) \\
70\% & recent errors & 0.64 (2.5) & 0.64 (10.0) & 0.67 (11.9) \\
 & ACI & 0.70 (3.0) & 0.70 (11.8) & 0.69 (12.7) \\
80\% & recent errors & 0.73 (3.5) & 0.73 (12.9) & 0.77 (16.1) \\
 & ACI & 0.80 (4.6) & 0.80 (16.0) & 0.79 (17.5) \\
90\% & recent errors & 0.85 (5.9) & 0.83 (18.1) & 0.87 (23.4) \\
 & ACI & 0.90 (8.2) & 0.90 (25.6) & 0.90 (25.5) \\
\midrule
\multicolumn{5}{l}{\textit{80\% level: coverage, and Winkler interval score (\% of nameplate; lower is better)}}\\
80\% & Twin, ACI & 0.80 / 6.1 & 0.80 / 20.1 & 0.79 / 24.1 \\
80\% & Twin, recent errors & 0.73 / 5.4 & 0.73 / 18.8 & 0.77 / 23.9 \\
80\% & Quantile LightGBM & 0.56 / 6.3 & 0.58 / 19.5 & 0.50 / 37.7 \\
\bottomrule
\end{tabular}
\end{table*}

\textit{Stability across test years.} The headline results rest on one test year per site. To show that this year is not unusually favourable, the main model was re-trained and re-tested at DKASC, where a decade of data exists, on every pair of consecutive years with data (train on year $Y$, test on $Y+1$), for the four fixed arrays (Table~\ref{tab:backtest}). From 2017 to 2025, the twin's median hourly nRMSE ranges from 1.33 to 2.58\% and its monthly energy error from 0.31 to 0.83\%; the 2025 test year used above (1.46\% for these four arrays) lies in the lower half of this range but is not the best year. Self-tuning improved the hourly and the monthly error in all 31 array-years ($p<10^{-8}$). The exception is 2016, when the weather station delivered faulty irradiance for weeks (the monthly correlation between station GHI and array power fell to 0.68 in June 2016, against more than 0.99 in normal months), so that the hourly error rose to 9\% while the monthly energy error stayed at 3.5\%; Section~\ref{sec:realfault} shows that the sensor-health layer removes most of this error.

\begin{table*}[!t]
\caption{Rolling-origin backtest at DKASC: the main model trained on year $Y$ and tested on year $Y+1$ (four fixed arrays; 2023 is missing). Median over arrays; hourly errors in \% of nameplate, daily and monthly errors in \% of the mean energy.}
\label{tab:backtest}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
 & & \multicolumn{2}{c}{Hourly nRMSE} & Hourly nMAE & Daily nMAE & \multicolumn{2}{c}{Monthly nMAE} \\
\cmidrule(lr){3-4}\cmidrule(lr){7-8}
Train/test & Arrays & static & twin & twin & twin & static & twin \\
\midrule
2015/2016 & 3 & 9.00 & 8.99 & 2.64 & 4.99 & 4.55 & 3.52 \\
2016/2017 & 4 & 2.17 & 1.65 & 1.16 & 1.57 & 2.21 & 0.70 \\
2017/2018 & 4 & 2.67 & 2.01 & 1.17 & 1.45 & 2.30 & 0.56 \\
2018/2019 & 4 & 1.73 & 1.33 & 0.93 & 1.17 & 1.42 & 0.31 \\
2019/2020 & 4 & 1.72 & 1.45 & 1.06 & 1.48 & 1.53 & 0.43 \\
2020/2021 & 4 & 3.07 & 2.27 & 1.35 & 1.75 & 1.94 & 0.58 \\
2021/2022 & 4 & 2.65 & 2.58 & 1.61 & 2.20 & 1.37 & 0.83 \\
2024/2025 & 4 & 1.80 & 1.46 & 0.99 & 1.36 & 1.52 & 0.35 \\
\bottomrule
\end{tabular}
\end{table*}

\textit{Cold start.} The twin is useful before a year of data exists (Fig.~\ref{fig:accuracy}; Supplementary Table~S2). The physics core alone reaches 5.8, 12.0 and 16.6\% nRMSE, and the first-week scale removes most of the systematic error (4.1, 8.1 and 11.6\%; $p=0.001$ in Hong Kong and $p<0.001$ in Brazil); one day of data is already enough for the scale. With eight weeks of local data, fine-tuning the transferred hybrid gives 7.8\% in Hong Kong and 9.0\% in Brazil, better than a model trained only on the same eight weeks (27 of 33 and 27 of 29 systems; both $p<0.001$). Without any on-site sensor, the twin driven by NASA POWER reaches 6.3\% in Australia and 11.2\% in Hong Kong; satellite irradiance is consistently better than the Open-Meteo reanalysis.

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_accuracy.pdf}
\caption{(a) Hourly nRMSE versus the amount of local data (median over systems). (b) Daily energy error of the local model with on-site sensors, Open-Meteo and NASA POWER.}
\label{fig:accuracy}
\end{figure*}

\subsection{Choice of the main model}
Table~\ref{tab:models} shows how the main model was chosen. Giving the physics-residual learners the clock hour and season, and using CatBoost, XGBoost or Extra Trees instead of LightGBM, lowers the error in Australia and Hong Kong. The stacked ensemble is the best static model in Australia and Hong Kong (1.51 and 5.42\%), and in Brazil, where the training year is incomplete and the plant locations are approximate, the black box is the best static learner. Self-tuning lowers the error of every learner, and after self-tuning the stacked ensemble is the best or equal best at all three sites. Most of the gain over the simple physics-feature hybrid comes from self-tuning and the time features rather than from stacking itself: against the simpler average of the hybrid, the black box and the MLP with the same self-tuning, stacking is better in Australia (1.30 against 1.53\%, all five arrays) and equivalent in Hong Kong and Brazil.

\begin{table*}[!t]
\caption{Main-model search with one year of local data: median hourly nRMSE (\%), static and with hourly self-tuning. All learners use the global 7-day factor here, so that they are compared on equal terms; the twin in Table~\ref{tab:main} uses the variant selected per system on validation, which gives slightly different values (e.g.\ 5.07 instead of 5.02\% in Hong Kong).}
\label{tab:models}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Learner & static & self-tuned & static & self-tuned & static & self-tuned \\
\midrule
PVUSA regression & 3.30 & -- & 7.20 & -- & 10.00 & -- \\
Hybrid (physics features) & 1.84 & 1.65 & 6.90 & 6.05 & 9.22 & 7.45 \\
Hybrid + time, LightGBM & 1.62 & 1.41 & 5.76 & 5.38 & 9.11 & 7.20 \\
Hybrid + time, CatBoost & 1.53 & 1.31 & 5.62 & 5.27 & 8.80 & 7.05 \\
Hybrid + time, XGBoost & 1.56 & 1.35 & 5.83 & 5.44 & 8.40 & 6.98 \\
Hybrid + time, Extra Trees & 1.54 & \textbf{1.30} & 5.45 & 5.06 & 8.93 & 6.86 \\
Black box, LightGBM & 1.96 & 1.72 & 5.79 & 5.39 & \textbf{8.00} & 7.44 \\
MLP (physics + time) & 1.80 & 1.66 & 6.11 & 5.26 & 9.88 & 7.23 \\
Stacked ensemble & \textbf{1.51} & \textbf{1.30} & \textbf{5.42} & \textbf{5.02} & 8.48 & \textbf{6.56} \\
\bottomrule
\end{tabular}
\end{table*}

\textit{Deep learning.} On the 25-system subset, the sequence models reach 6.9--7.3\% median nRMSE on clean data against 7.0\% for the static stacked ensemble. With the same (zero) tuning budget, the stacked ensemble is better than the LSTM (18 of 25 systems, $p=0.007$) and statistically equivalent to the CNN-LSTM, the transformer and the physics-informed transformer ($p=0.20$--$0.46$); in Australia it is clearly more accurate (1.5\% against 2.0--2.6\%), whereas the physics-informed transformer is slightly better in Brazil. We therefore do not claim that the tree ensemble is a better learner than a sequence model. It is chosen because it is as accurate, trains in under 30~s per system on two CPU cores, and is retrained monthly at negligible cost; the self-tuned twin is better than every static sequence model on 21--23 of the 25 systems ($p<10^{-4}$), but since self-tuning is model-agnostic, this gain would also apply to a self-tuned sequence model.

\subsection{Forecasting 1 to 24 hours ahead}
Table~\ref{tab:forecast} and Fig.~\ref{fig:forecast} show the forecasts. Smart persistence is hard to beat one hour ahead but fails beyond a few hours, when it cannot know about clouds that have not yet arrived; at 6 and 24~h, day-ahead persistence is the stronger reference. From measurements alone, the stacked ensemble beats the best persistence forecast on all 5 Australian arrays, 32 of 33 Hong Kong rooftops and all 29 Brazilian plants at every horizon, with median skills of 9--24\%. Extra Trees is the best single learner and almost as good as the stack.

Numerical weather prediction is what makes day-ahead forecasts accurate. With the archived forecasts at DKASC, Extra Trees reaches 5.5, 8.1 and 8.7\% nRMSE at 1, 6 and 24~h, i.e.\ mean absolute errors of 2.7, 4.1 and 4.5\% of nameplate, and skills of 15, 37 and 32\% over persistence. The NWP forecast passed through the physics core alone reaches 9.2--9.6\%, so the learners, which also see the recent measurements, add about one point at 6 and 24~h and much more at 1~h. The physics-informed transformer matches Extra Trees at 24~h (8.7\%) but is worse at 1~h. Self-tuning, which helps the current power, did not improve the forecasts: with NWP, it raised the error of Extra Trees from 5.47 to 5.52, 8.05 to 8.31 and 8.67 to 8.95\% at 1, 6 and 24~h (worse on all five arrays at every horizon), and from measurements alone it raised the 24-h error from 11.1 to 11.8\% in Australia and from 15.4 to 15.7\% in Hong Kong and helped only 12 of 29 Brazilian plants. A seven-day correction lags behind the weather-driven errors that dominate forecasts, so the twin applies it only to the nowcast.

\begin{table*}[!t]
\caption{Hourly forecast error (nRMSE, \% of nameplate; median over systems) by horizon. Persistence: smart persistence at 1~h, day-ahead persistence at 6 and 24~h. Bold: best per column.}
\label{tab:forecast}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccccc}
\toprule
 & \multicolumn{3}{c}{Australia (5)} & \multicolumn{3}{c}{Hong Kong (33)} & \multicolumn{3}{c}{Brazil (29)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Model & 1 h & 6 h & 24 h & 1 h & 6 h & 24 h & 1 h & 6 h & 24 h \\
\midrule
\multicolumn{10}{l}{\textit{Measurements only}}\\
Persistence & 6.5 & 12.8 & 12.8 & 9.3 & 16.7 & 16.7 & 14.3 & 22.3 & 22.2 \\
LightGBM & 6.0 & 10.3 & 12.4 & 8.7 & 16.1 & 17.9 & 13.7 & 20.2 & 20.9 \\
CatBoost & 5.9 & 10.4 & 12.4 & 8.5 & 15.9 & 17.8 & 13.4 & 20.2 & 21.5 \\
Extra Trees & 5.8 & 10.0 & 11.1 & \textbf{8.0} & \textbf{14.5} & \textbf{15.4} & \textbf{12.9} & \textbf{18.8} & 18.6 \\
MLP & 6.3 & 9.9 & \textbf{10.7} & 9.2 & 15.6 & 16.4 & 22.2 & 25.9 & 27.2 \\
Stacked ensemble & \textbf{5.7} & \textbf{9.8} & 11.1 & \textbf{8.0} & 14.6 & \textbf{15.4} & \textbf{12.9} & \textbf{18.8} & \textbf{18.4} \\
\midrule
\multicolumn{10}{l}{\textit{With NWP forecasts (Australia)}}\\
NWP + physics core & 9.2 & 9.2 & 9.6 & & & & & & \\
Extra Trees & \textbf{5.5} & \textbf{8.1} & \textbf{8.7} & & & & & & \\
Stacked ensemble & 5.8 & 8.3 & 9.0 & & & & & & \\
Transformer, physics-informed & 7.0 & 8.3 & \textbf{8.7} & & & & & & \\
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_forecast.pdf}
\caption{Forecasting. (a) Hourly nRMSE by horizon in Australia with archived NWP forecasts. (b) Median skill of the stacked ensemble over the best persistence forecast by site and horizon from measurements only; stars: Australia with NWP.}
\label{fig:forecast}
\end{figure*}

\textit{Comparison with published results.} Results on DKASC are rarely directly comparable, because studies use different arrays, resolutions, horizons, test periods and normalizations. As a reference point, Song \textit{et al.}~\cite{song2025} report a normalized MAE of about 5\% and a normalized RMSE of about 10\% for 5-min-ahead probabilistic forecasts on three DKASC arrays. The twin's 1-h-ahead forecast with NWP has an nMAE of 2.7\% and an nRMSE of 5.5\% on a full year of hourly data from five arrays, and its current-power prediction an nMAE of 0.9\%. For day-ahead forecasts on 13 DKASC plants, Jiang \textit{et al.}~\cite{jiang2023} report a normalized MAE of 2.64\% and RMSE of 5.72\% for the site total without weather data at forecast time; their errors are normalized by the maximum power over all hours, including the night, and refer to the sum of 13 plants, which smooths the variability, whereas the twin's 4.5\% nMAE at 24~h refers to daylight hours of single arrays, i.e.\ about half as many hours with non-zero error. Hourly averaging also smooths the minute-scale variability that dominates 5-min forecasts. These numbers therefore show that the twin is competitive with recent deep-learning models on this benchmark rather than that it is better; what the twin adds is that the same model also works at new sites, with faulty sensors and in two further climates.

\subsection{Robustness to sensor noise}
Table~\ref{tab:noise} and Fig.~\ref{fig:noise} show how the main model behaves when the pyranometer becomes noisy, on the 38 systems with online weather. Fed by the raw sensor, the clean-trained stacked ensemble degrades quickly: at 2~dB its median nRMSE rises from 5.3 to 23.1\%. Noise injection limits this to 15.7\%, but costs accuracy on clean data (6.3\%), and a LightGBM model that receives the online weather as extra features and is trained with noise injection, the strongest baseline with the same information as the twin, reaches 10.9\%.

The twin combines the strengths of both. Its switching threshold $\tau$ is selected per site on the validation period with injected noise, like the recalibration settings ($\tau=0.3$ in Australia and $0.95$ in Hong Kong, from 0.3--0.95 and a soft blend). While the sensor is healthy, its sensor weight stays near one and it keeps the clean-trained ensemble: on clean data it is better than the online-feature baseline on 34 of 38 systems (5.3 against 6.3\%, $p<10^{-7}$). When the sensor fails, fusion pulls the input toward the online value and the twin switches to the noise-robust ensemble: at 5 and 2~dB and with time-correlated noise it is the best model on all 38 systems ($p<10^{-11}$), with 9.1, 9.4 and 9.5\%, i.e.\ 59\% below the stacked ensemble on the raw sensor and 13\% below the online-feature baseline at 2~dB. At 20 and 10~dB the twin and the baseline have the same median error (6.8 and 8.6\%); at 10~dB the baseline is slightly better on 28 of 38 systems. The validated threshold matters in this transition region: with the a-priori threshold $\tau=0.5$, the twin reached 10.1\% at 10~dB, because the sensor weight in Hong Kong (0.70) was still above it. Supplementary Table~S3 shows the sensitivity to $\tau$. In Australia, the sensor weight falls quickly with noise (0.27 at 10~dB), so $\tau$ trades accuracy on clean data (1.7\% at $\tau=0.3$ against 2.3\% at 0.95) against accuracy at 10~dB (6.4 against 5.8\%); in Hong Kong the weight stays near the boundary at 10~dB for long stretches, and a high threshold or the soft blend, which changes smoothly with $w_t$ and cannot flip back and forth, is better there. The validation period picked the best option in Hong Kong and a near-best one in Australia. The results with white and with time-correlated noise are almost identical, i.e.\ the twin does not rely on averaging noise over time. In a complementary test with sensor-only learners, sequence models trained with noise injection were the most robust under white noise but lost this advantage under correlated noise, which confirms that a second information source, not a more complex learner, is what makes the prediction robust.

\begin{table*}[!t]
\caption{Median hourly nRMSE (\%) of the main model under input noise on GHI and temperature, for the 38 systems with online weather. Stacked: stacked ensemble; NI: noise injection; AR: time-correlated noise ($\rho=0.9$).}
\label{tab:noise}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
Model & Clean & 20 dB & 10 dB & 5 dB & 2 dB & 2 dB AR \\
\midrule
\multicolumn{7}{l}{\textit{All 38 systems}}\\
Stacked, clean training, raw sensor & \textbf{5.3} & \textbf{6.8} & 12.4 & 18.4 & 23.1 & 23.1 \\
Stacked, NI, raw sensor & 6.3 & 7.2 & 10.4 & 13.1 & 15.7 & 15.8 \\
LightGBM + online features, NI & 6.3 & \textbf{6.8} & \textbf{8.6} & 9.8 & 10.9 & 10.6 \\
Twin (fusion + switching) & \textbf{5.3} & \textbf{6.8} & \textbf{8.6} & \textbf{9.1} & \textbf{9.4} & \textbf{9.5} \\
\midrule
\multicolumn{7}{l}{\textit{Australia (5)}}\\
Stacked, clean training, raw sensor & \textbf{1.5} & 5.1 & 13.4 & 20.2 & 24.6 & 24.1 \\
Stacked, NI, raw sensor & 4.7 & 5.7 & 8.9 & 11.8 & 14.0 & 13.8 \\
LightGBM + online features, NI & 3.7 & \textbf{4.2} & \textbf{5.6} & 6.7 & 7.4 & 7.0 \\
Twin (fusion + switching) & 1.7 & 5.2 & 6.4 & \textbf{6.3} & \textbf{6.4} & \textbf{6.3} \\
\midrule
\multicolumn{7}{l}{\textit{Hong Kong (33)}}\\
Stacked, clean training, raw sensor & \textbf{5.4} & 7.0 & 12.4 & 17.8 & 22.3 & 22.6 \\
Stacked, NI, raw sensor & 6.8 & 7.3 & 10.5 & 14.0 & 16.2 & 16.5 \\
LightGBM + online features, NI & 6.5 & \textbf{6.9} & \textbf{8.6} & 10.2 & 11.1 & 11.1 \\
Twin (fusion + switching) & \textbf{5.4} & 7.0 & 9.1 & \textbf{9.2} & \textbf{9.6} & \textbf{9.5} \\
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_noise.pdf}
\caption{Hourly nRMSE of the main model under Gaussian noise on GHI and temperature (median over systems): stacked ensemble on the raw sensor, with noise injection (NI), LightGBM with online features and NI, and the twin with fusion and model switching. AR: time-correlated noise ($\rho=0.9$) at 2~dB.}
\label{fig:noise}
\end{figure*}

\subsection{Robustness to sensor faults}
\label{sec:faults}
Fig.~\ref{fig:faults} and Table~\ref{tab:faults} show the main model under realistic pyranometer faults, with the recalibration settings selected on the validation period ($\delta=5$\%, $w=14$~d in Australia; $\delta=5$\%, $w=28$~d in Hong Kong; all candidates in Supplementary Table~S5). In Australia, the stacked ensemble fed by the faulty sensor loses accuracy in proportion to the fault: a $-15$\% calibration offset raises its error from 1.5 to 7.4\%, and a frozen sensor to 4.8\%. The twin stays at 2.7--3.1\% for offsets, drift, spikes and frozen readings. It is better than the raw-sensor ensemble on all five arrays for each of these faults, and better than the online-feature baseline on all five arrays except for frozen readings (four of five). When 20\% of hours have no reading, it still predicts every hour (3.5\%), whereas a model that needs the sensor covers only 80\% of them. Using an online reference that is seven days old, as an archive product would be, changes the results by at most 0.4 points.

In Hong Kong, where the online weather agrees less well with the biased pyranometer, the twin is better than the raw-sensor ensemble on 26 of 33 rooftops for the $-15$\% offset, 29 for the $+10$\% offset, 31 for spikes and 30 for frozen readings; drift is handled equally well by both (17 of 33). Over all 38 systems, the twin is better than the raw-sensor ensemble for offsets, spikes and frozen readings ($p\le0.001$) and equivalent for drift ($p=0.06$), and better than the online-feature baseline for offsets, drift, spikes and gaps ($p\le0.01$) and equivalent for frozen readings. The price of this protection is a higher error when the sensor is healthy (2.5 against 1.5\% in Australia, 6.3 against 5.4\% in Hong Kong), because the trailing ratio between sensor and online data also fluctuates naturally and triggers rescaling on about a quarter of the hours. A 28-day window halves this cost in Australia (2.0\%) while keeping the fault errors at 2.4--3.3\% (Supplementary Table~S5), and in a real installation rescaling can be confined to periods in which the ratio stays outside the band. The cost is small compared with the 7.4\% that a single calibration error causes, and Section~\ref{sec:realfault} shows that on a real sensor fault the gain is much larger.

\begin{table*}[!t]
\caption{Median hourly nRMSE (\%) of the main model under sensor faults in the test period. Twin: stacked ensemble on the recalibrated and repaired sensor (settings selected on validation). *Only the 80\% of hours with data; the twin covers all hours.}
\label{tab:faults}
\centering
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Site & Model & None & $-15$\% & $+10$\% & Drift & Spikes & Frozen & Gaps \\
\midrule
\multirow{4}{*}{Australia} & Stacked ensemble, raw sensor & \textbf{1.5} & 7.4 & 4.3 & 3.4 & 3.8 & 4.8 & 1.5* \\
 & LightGBM + online features & 3.7 & 4.3 & 4.2 & 4.0 & 3.8 & 4.0 & 5.3 \\
 & Twin & 2.5 & \textbf{2.7} & \textbf{2.9} & \textbf{2.8} & \textbf{2.9} & \textbf{3.1} & \textbf{3.5} \\
 & \quad reference 7~d late & 2.6 & 3.1 & 3.0 & 2.9 & 3.1 & 3.2 & 3.6 \\
\midrule
\multirow{4}{*}{Hong Kong} & Stacked ensemble, raw sensor & \textbf{5.4} & 6.4 & 7.2 & \textbf{6.1} & 7.4 & 7.8 & 5.4* \\
 & LightGBM + online features & 6.5 & 6.8 & 6.8 & 6.6 & \textbf{6.7} & \textbf{6.9} & 8.9 \\
 & Twin & 6.3 & \textbf{6.2} & \textbf{6.4} & 6.2 & 6.8 & 7.0 & \textbf{7.4} \\
 & \quad reference 7~d late & 6.3 & 6.1 & 6.3 & 6.3 & 6.8 & 7.0 & 7.5 \\
\bottomrule
\end{tabular}}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_faults.pdf}
\caption{Hourly nRMSE of the main model under sensor faults: stacked ensemble on the faulty sensor, LightGBM with online features, and the twin with recalibration and repair. *Gaps: the stacked ensemble on the raw sensor covers only the 80\% of hours with data.}
\label{fig:faults}
\end{figure*}

\subsection{A real sensor fault}
\label{sec:realfault}
The tests above inject faults. The DKASC record also contains a real one: in mid-2016 the weather station delivered faulty irradiance for weeks (Section~\ref{sec:results}, Table~\ref{tab:backtest}). Table~\ref{tab:realfault} repeats the multi-year backtest with the sensor-health layer switched on, using the settings selected for Australia ($\delta=5$\%, $w=14$~d, $\tau=0.3$) and the archived NASA POWER and Open-Meteo data of each year as reference. In the faulty year, the layer cuts the hourly error from 9.0 to 3.4\% and the monthly energy error from 3.4 to 0.3\%, i.e.\ to the level of a normal year, on all three arrays. In the seven years without a station fault it costs a median 0.4 points of hourly error (range $-0.1$ to $+0.9$), for the reason discussed above. Averaged over all 31 array-years, the twin with the layer is more accurate than without it (2.55 against 2.67\% hourly, 0.53 against 0.69\% monthly): the layer works as insurance, with a small premium in normal years and a large pay-out when the sensor fails.

\begin{table*}[!t]
\caption{The sensor-health layer on a real station fault: multi-year backtest at DKASC (train on year $Y$, test on $Y+1$; four fixed arrays), main model with and without the layer, both with the global 7-day self-tuning. Median over arrays; hourly nRMSE in \% of nameplate, monthly nMAE in \% of the mean monthly energy.}
\label{tab:realfault}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}
\toprule
 & & \multicolumn{2}{c}{Hourly nRMSE} & \multicolumn{2}{c}{Monthly nMAE} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Train/test & Arrays & raw sensor & twin & raw sensor & twin \\
\midrule
2015/2016 (station fault) & 3 & 8.99 & 3.36 & 3.36 & 0.33 \\
2016/2017 & 4 & 1.62 & 2.07 & 0.29 & 0.31 \\
2017/2018 & 4 & 2.15 & 2.51 & 0.24 & 0.51 \\
2018/2019 & 4 & 1.45 & 1.80 & 0.20 & 0.28 \\
2019/2020 & 4 & 1.42 & 1.99 & 0.23 & 0.32 \\
2020/2021 & 4 & 2.26 & 2.88 & 0.52 & 0.61 \\
2021/2022 & 4 & 2.58 & 3.04 & 0.77 & 0.84 \\
2024/2025 & 4 & 1.49 & 2.22 & 0.19 & 0.59 \\
\midrule
Mean of all 31 array-years & & 2.67 & 2.55 & 0.69 & 0.53 \\
\bottomrule
\end{tabular}
\end{table*}

\subsection{Degradation and remaining useful life}
The degradation layer can be assessed only where a multi-year record exists, i.e.\ at a single site; the results below are therefore a demonstration of the method on four arrays rather than a validated capability. Fig.~\ref{fig:longterm} and Table~\ref{tab:rul} show the long-term health of the four fixed DKASC arrays over 2015--2025 (the tracker A1 lost sub-arrays during this period and is not assessed). The on-site pyranometer drifted upward by 0.3--0.5\% per year against NASA POWER, Open-Meteo and the clear-sky model on clear days [Fig.~\ref{fig:longterm}(b)], so a PLR computed from it overstates the loss by about this amount; for A5, for example, it gives $-0.65$\%/year against $-0.19$ to $-0.38$\%/year from online weather. The sensor-free PLR is $-0.47$ to $-0.75$\%/year for the a-Si, CdTe and older poly-Si arrays, within the range reported for these technologies~\cite{jordan2013}, and the loss of the youngest array (A5, 2016) is not significant. The amorphous-silicon array A2, installed in 2008, has a state of health of 89\% and a remaining life to the 80\% threshold of 16 years with a P10--P90 range of 4--63 years; for the poly-Si array A4 it is 13 years (6--27 years). The state of health assumes that the loss rate measured since 2015 also held since installation; if the loss had begun only in 2015, the SOH would be 92--95\% for A2--A4 and the median RULs 3--7 years longer (A2 23, A3 32, A4 16 years). These ranges are wide: with ten years of data and loss rates below 1\%/year, the uncertainty of the PLR dominates, so the RUL is useful mainly to separate arrays that are clearly ageing (A4) from those whose loss is not yet measurable (A5), and its point values should not be read without their intervals.

\begin{table*}[!t]
\caption{Demonstration of the degradation layer on the four fixed DKASC arrays (single site), 2015--2025: sensor-free PLR (median and 95\% interval), state of health in mid-2025 and remaining useful life to 80\% (median and P10--P90 range).}
\label{tab:rul}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lllccc}
\toprule
Array & Technology & Installed & PLR (\%/year) & SOH (\%) & RUL (years) \\
\midrule
A2 & a-Si & 2008 & $-0.60$ [$-1.20$, $+0.05$] & 89 & 16 [4--63] \\
A3 & CdTe & 2010 & $-0.47$ [$-0.87$, $-0.07$] & 93 & 27 [12--83] \\
A4 & poly-Si & 2012 & $-0.75$ [$-1.16$, $-0.38$] & 90 & 13 [6--27] \\
A5 & poly-Si & 2016 & $-0.26$ [$-0.76$, $+0.13$] & 98 & loss not significant \\
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_longterm.pdf}
\caption{Long-term health of the DKASC arrays. (a) Quarterly performance index; (b) drift of the on-site pyranometer against three references; (c) year-on-year PLR from on-site and online weather; (d) state of health from the sensor-free PLR with the 80\% end-of-life threshold.}
\label{fig:longterm}
\end{figure*}

\subsection{Case study: Pakistan}
No measured PV power from Pakistan is publicly available, so we assess the twin there in three steps: how the climate compares with the three PV sites, how good the online weather is that a sensor-free twin would use, and how accurate the twin is on semi-synthetic data.

\textit{Climate.} Table~\ref{tab:pak} compares the nine ground stations with the PV sites. The northern stations (Peshawar, Islamabad, Lahore) have 75--79\% clear daylight hours and a day-to-day coefficient of variation of daily GHI of 0.25--0.29, very close to the Brazilian site (77\%, 0.24); the stations of southern Punjab, Sindh and Balochistan are as clear as Alice Springs (86\%, 0.23) or clearer (87--96\%, 0.12--0.19). None resembles cloudy, urban Hong Kong (43\%, 0.47). The errors measured at the Australian and Brazilian sites are therefore the relevant expectation for Pakistan, and the Hong Kong results are a pessimistic bound.

\textit{Online weather.} NASA POWER has a lower daily GHI error than Open-Meteo at eight of the nine stations (5.2--13.0\% against 8.3--20.9\%); the exception is Peshawar, where both overestimate strongly. In the north, Open-Meteo overestimates winter GHI by 15--26\%, the smog season, and NASA POWER by up to 19\% (Fig.~\ref{fig:pakistan}). For the annual yield of a south-facing array tilted at the latitude angle, a sensor-free model driven by Open-Meteo would be 8--18\% too high at the five northern stations, and one driven by NASA POWER up to 21\% too high in Peshawar but within $\pm$9\% elsewhere.

\textit{Semi-synthetic test.} To quantify what this means for the twin, the ``measured'' power of a 1~kWp array at each station is simulated from the ground irradiance and temperature with a reference model that deliberately differs from the twin's physics core: Perez transposition, Faiman cell temperature, a temperature coefficient of $-0.40$\%/K, 10\% system losses, soiling that accumulates by 0.15\%/day (0.3\%/day in the dusty winter months) with cleaning every 30 days, inverter clipping at a DC/AC ratio of 1.25 and 1\% measurement noise. The twin sees only NASA POWER weather and this power. The physics core alone has a median monthly energy error of 4.7\%, and 16.7\% in Peshawar; the first-week scale alone does not always help, because soiling and clipping change after the first week. With hourly self-tuning, the monthly energy error is 0.44--1.42\% (median 0.73\%), the energy bias over the whole period is within $\pm$0.9\% at all nine stations, and the hourly nMAE is 3.0--5.1\% (median 4.1\%), close to the errors measured at the Brazilian plants. With an idealized reference, i.e.\ the twin's own physics core, the monthly error is similar (0.45--1.34\%), so the result does not depend on the reference matching the twin. The test shows that a few days of inverter data and continuous self-tuning remove the large regional bias of online irradiance, although it cannot replace measured PV power from Pakistan.

\begin{table*}[!t]
\caption{Pakistan case study (stations north to south) and the three PV sites. Clear share: daylight hours with $k_t>0.6$; CV: day-to-day coefficient of variation of daily GHI. Yield bias: annual energy of a 1~kWp array computed from online weather relative to ground data (OM: Open-Meteo; NP: NASA POWER). Daily GHI error: nRMSE in \% of mean daily GHI. Twin: semi-synthetic test with a realistic reference system and NASA POWER weather, after the first-week scale and self-tuning (hourly nMAE, daily nRMSE, monthly nMAE). $^{\dagger}$Tier~1 station.}
\label{tab:pak}
\centering
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{2}{c}{Climate} & \multicolumn{2}{c}{Daily GHI error} & \multicolumn{2}{c}{Yield bias (\%)} & Yield & \multicolumn{3}{c}{Twin (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){9-11}
Site & clear & CV & OM & NP & OM & NP & kWh/kWp & hourly & daily & monthly \\
\midrule
Peshawar & 75\% & 0.27 & \textbf{18.5} & 20.9 & $+17.0$ & $+20.7$ & 1392 & 5.1 & 13.3 & 1.42 \\
Islamabad$^{\dagger}$ & 78\% & 0.29 & 17.3 & \textbf{12.2} & $+10.1$ & $+6.9$ & 1486 & 5.0 & 11.3 & 0.67 \\
Lahore & 79\% & 0.25 & 20.9 & \textbf{13.0} & $+17.5$ & $+8.2$ & 1386 & 4.4 & 10.6 & 0.88 \\
Multan & 87\% & 0.19 & 18.2 & \textbf{10.0} & $+13.0$ & $+0.5$ & 1504 & 4.2 & 11.0 & 0.94 \\
Bahawalpur$^{\dagger}$ & 90\% & 0.18 & 15.3 & \textbf{8.1} & $+8.4$ & $-3.1$ & 1615 & 3.9 & 8.7 & 1.02 \\
Quetta & 90\% & 0.19 & 9.2 & \textbf{7.0} & $+2.2$ & $+2.7$ & 1908 & 4.1 & 7.5 & 0.50 \\
Khuzdar & 93\% & 0.13 & 8.3 & \textbf{5.2} & $-1.1$ & $-1.9$ & 1926 & 3.7 & 5.7 & 0.44 \\
Hyderabad & 96\% & 0.12 & 9.8 & \textbf{9.2} & $+0.3$ & $-6.6$ & 1793 & 3.0 & 6.1 & 0.46 \\
Karachi & 88\% & 0.17 & 14.4 & \textbf{11.9} & $+8.3$ & $+5.7$ & 1627 & 3.7 & 9.1 & 0.73 \\
\midrule
Alice Springs & 86\% & 0.23 & & & & & & & & \\
Hong Kong & 43\% & 0.47 & & & & & & & & \\
Brazil & 77\% & 0.24 & & & & & & & & \\
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_pakistan.pdf}
\caption{Online weather against the nine ground stations in Pakistan: (a) seasonal bias of online GHI (bars: Open-Meteo; diamonds: NASA POWER); (b) bias of the annual PV yield that a model driven by online weather would predict.}
\label{fig:pakistan}
\end{figure*}

\subsection{The digital twin in operation}
The twin runs as a web application. For reproducibility, it replays the measured data of each site hour by hour and shows, at every hour, only what the twin could have known at that time (Fig.~\ref{fig:dt}). For each system, the dashboard displays the measured power and the twin's prediction with its 80\% interval, the forecasts for +1, +6 and +24~h and the day-ahead curve, and the energy of the day. A sensor-health panel shows the state of the pyranometer (healthy, recalibrated, or replaced by online weather), its weight in the fusion, the model in use and the on-site and online irradiance; a self-tuning panel shows the current correction factor and the error of the static and the self-tuned model over the past week; and an asset-health panel shows the PLR, the state of health and the remaining useful life. Events such as a detected sensor fault, a model switch or a measured power below the P10 bound are logged with their time. In the replay of Fig.~\ref{fig:dt}, the pyranometer of array A4 under-reads by 15\% from 7 February 2025 and freezes on 15 February: the twin recalibrates it against NASA POWER once the 14-day ratio leaves the 5\% band and replaces the frozen readings, so that its prediction follows the measured power, whereas the same model fed by the raw sensor predicts too little; over the replayed week the twin's mean absolute error is 3.0\% of nameplate against 5.7\% with the raw sensor. Power alerts are suppressed while the sensor is replaced by online weather, so that a sensor fault is not reported as a system fault. In live operation the same code receives the current measurements and the current online weather instead of the replay. On one x86 core, a prediction including the physics core takes about 40~ms, and the stacked ensemble with its out-of-fold weight fitting trains in under 30~s on two cores, which is light enough for monthly retraining on edge hardware.

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_dt.png}
\caption{Web dashboard of the digital twin replaying Alice Springs (array A4) at 13:00 on 17 February 2025 with an injected pyranometer fault ($-15$\% offset from 7 February, frozen readings on 15 February): prediction now with 80\% interval, forecasts for +1, +6 and +24~h and the day-ahead curve, sensor health with fusion weight and model in use, self-tuning, degradation and remaining useful life, and the event log.}
\label{fig:dt}
\end{figure*}

\section{Discussion}
\label{sec:discussion}
\textit{What makes the twin accurate.} Three ingredients account for most of the accuracy. The physics core supplies the shape of the daily and seasonal curves and makes the twin usable from the first hour. Time features and strong tree learners capture site-specific shading and clipping once a year of data is available. Hourly self-tuning from the measured power removes slow biases that no static model can know; it was the largest single gain in Hong Kong and Brazil and brought the monthly energy error to about 1\% or less at all sites. For forecasts beyond a few hours, the source of skill is the weather forecast: the physics core alone turned NWP into a 24-h forecast 25\% better than persistence, and the learners added a further 7 points of skill.

\textit{Why a second information source matters.} The real station fault of 2016 shows the value of the sensor-health layer most clearly: without it, a single faulty sensor raised the monthly energy error tenfold; with it, the year looked like any other. With noise injection, all learners end up within about a point of each other, and the apparent advantage of sequence models under white noise vanishes when the noise is correlated in time. The robustness came instead from online weather used in a way that depends on the sensor's condition: recalibration and repair for faults, and fusion with model switching for noise. The same reasoning applies to degradation: a pyranometer that drifts by a few tenths of a percent per year, as the DKASC sensor did, would double the apparent loss of a young array, whereas online weather is a stable reference over a decade.

\textit{Relevance for Pakistan.} Pakistan's climates resemble those of the Brazilian site in the north and of Alice Springs in the south, where the twin predicted monthly energy within 0.2--0.6\%. The main risk for a sensor-free twin there is the winter overestimation of online irradiance in the north, of up to 21\% in annual yield; the semi-synthetic test, which uses no measured Pakistani PV power, indicates that the first-week scale and self-tuning remove it. Confirming this on measured generation is the most important next step. The day-ahead forecast is what turns this into value under net billing: it tells the owner when to run pumps, cooling or battery charging so that the energy is used on site.

\textit{Deployment.} Fusion and switching need the online value of the current hour, which forecast-based services such as Open-Meteo provide; archive products such as NASA POWER arrive days later and suit recalibration and degradation analysis, and recalibration tolerated a reference delayed by a week. Rescaling should be enabled only where the validation period shows a benefit, which the selection procedure ensures. A frozen copy of the model should be kept for deviation alerts, so that faults are not learned away.

\textit{Limitations and next steps.} Three sites provide PV power, and one has anonymized locations, so the online-weather and robustness experiments cover the 38 systems of two sites, and the causal NWP experiments one site, since the forecast archive begins in 2024. The Pakistan results rest on ground irradiance from 2014--2017 and on semi-synthetic power. The next step is a deployment on monitored Pakistani rooftops: newer ground measurements from the national solar resource programme can be requested from the Alternative Energy Development Board, and installers and universities hold inverter data from thousands of systems, which the twin can use without any on-site sensor.

\section{Conclusion}
\label{sec:conclusion}
We presented a self-tuning, physics-informed digital twin for PV power prediction and evaluated it on 67 systems in three climates. Its physics core works without training data, a few days of inverter data calibrate it, and with a year of data a stacked ensemble with hourly self-tuning predicted the current power with median mean absolute errors of 0.9, 3.2 and 4.5\% of nameplate and the monthly energy within 0.2--1.1\%, with hourly errors of 1.3--2.6\% in seven of eight test years at the Australian site (the eighth had a faulty station sensor) and adaptive conformal intervals at their nominal coverage. With strictly causal weather forecasts, it predicted the power 1, 6 and 24~h ahead with mean absolute errors of 2.7, 4.1 and 4.5\%, up to 37\% better than persistence. Its sensor-health layer kept the prediction reliable when the pyranometer failed, with less than half the error of the same model on the raw sensor under heavy noise 2.7--3.0\% under calibration faults, and a cut from 9.0 to 3.4\% on a real station fault, and its sensor-free degradation analysis, demonstrated on four arrays at one site, avoided the bias of a drifting sensor. For Pakistan, where no measured PV power was available, the ground stations and a semi-synthetic test indicate that a twin calibrated on inverter data can predict monthly energy within about 1.5\% without any on-site sensor; this remains to be confirmed on measured local generation. Future work will deploy the twin on monitored Pakistani rooftops and couple its day-ahead forecasts with load and battery scheduling.


\printcredits

\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Data availability}
All datasets are public~\cite{dkasc,lin2025,dejesus2026,esmap,openmeteo,nasapower,openmeteoprev}. The operating settings selected for every system are given in Supplementary Table~S1, and the supplementary material contains the cold-start, sensitivity and recalibration-candidate tables. The code, the experiment scripts (one per table and figure) and the web twin are available from the authors and will be released in a public repository on publication. % TODO: insert the GitHub/Zenodo link

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
% Required by the journal. Keep this section and complete it truthfully before submission.
During the preparation of this work the authors used generative AI tools to assist with writing and debugging analysis code, drafting and editing text, and checking references and numerical consistency. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article. % TODO: authors to confirm this statement is complete and accurate

\section*{Funding}
% TODO: confirm with all authors before submission.
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\section*{Acknowledgements}
The authors thank the Desert Knowledge Australia Solar Centre for the DKASC data; Lin \textit{et al.} for the Hong Kong rooftop dataset; de Jesus \textit{et al.} for BR-PVGen; the World Bank and ESMAP, with NUST, UET Lahore, MUET, NED UET and BUET Khuzdar as station hosts, for the Pakistan solar measurements; the NASA Langley Research Center POWER Project, funded through the NASA Earth Science/Applied Science Program; and Open-Meteo for historical weather data and forecasts (CC~BY~4.0).


\bibliographystyle{elsarticle-num}
\bibliography{refs}

\vskip3pt
\section*{Vitae}
% CAEE requires a short biography (maximum 100 words) and a passport-type photograph of every author.
% TODO: replace the placeholder photographs and complete the biographies.
\bio{figures/photo_placeholder.png}
\textbf{Anonymous Author} is with the Anonymous Institution. [Biography to be completed: degrees, current position and research interests, maximum 100 words.]
\endbio

\bio{figures/photo_placeholder.png}
\textbf{Anonymous Author} is an Electrical Engineering student in the Anonymous Institution. His work spans hardware, software, machine learning and communications, with a focus on bridging engineering theory and practical hardware--software implementation. His research interests include photovoltaic power prediction, digital twins, smart metering and data-driven monitoring of energy systems.
\endbio

\bio{figures/photo_placeholder.png}
\textbf{Anonymous Author} is with the Anonymous Institution. [Biography to be completed: degrees, current position and research interests, maximum 100 words.]
\endbio

\end{document}
'''

# ====================================================================================================
# journal/refs.bib
# ====================================================================================================
FILES['journal/refs.bib'] = r'''
@misc{dkasc,
  author       = {{Desert Knowledge Australia Solar Centre}},
  title        = {{DKASC}, {A}lice {S}prings: Data Download},
  howpublished = {\url{https://dkasolarcentre.com.au/download}},
  note         = {Accessed: Nov. 2026},
  year         = {2026}
}

@article{song2025,
  author  = {Song, Zhe and Xiao, Fu and Chen, Zhe and Madsen, Henrik},
  title   = {Probabilistic ultra-short-term solar photovoltaic power forecasting using natural gradient boosting with attention-enhanced neural networks},
  journal = {Energy and AI},
  volume  = {20},
  pages   = {100496},
  year    = {2025},
  doi     = {10.1016/j.egyai.2025.100496}
}

@article{jiang2025,
  author  = {Jiang, Xuetao and Gou, Yuchun and Jiang, Meiyu and Luo, Lihui and Zhou, Qingguo},
  title   = {Photovoltaic Power Forecasting with Weather Conditioned Attention Mechanism},
  journal = {Big Data Mining and Analytics},
  volume  = {8},
  number  = {2},
  pages   = {326--345},
  year    = {2025},
  doi     = {10.26599/BDMA.2024.9020066}
}

@article{gibbs2021,
  author  = {Gibbs, Isaac and Cand{\`e}s, Emmanuel},
  title   = {Adaptive Conformal Inference Under Distribution Shift},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {34},
  pages   = {1660--1672},
  year    = {2021}
}

@misc{ember2025,
  author       = {{Ember}},
  title        = {Global Electricity Review 2025},
  howpublished = {Ember, London, UK, \url{https://ember-energy.org/latest-insights/global-electricity-review-2025/}},
  year         = {2025}
}

@article{bak2025,
  author  = {Bak, Seongho and Choi, Sowon and Yang, Donguk and Kim, Doyoon and Rho, Heeseon and Lee, Kyoobin},
  title   = {Transfer Learning for Photovoltaic Power Forecasting Across Regions Using Large-Scale Datasets},
  journal = {IEEE Access},
  volume  = {13},
  pages   = {136175--136190},
  year    = {2025},
  doi     = {10.1109/ACCESS.2025.3591040}
}

@article{oh2026,
  author  = {Oh, Wonwook and Kim, Minseong and Kim, Jincheol and Park, Nochang},
  title   = {Power estimation and degradation detection in photovoltaic systems using machine learning},
  journal = {Sustainable Energy Technologies and Assessments},
  volume  = {90},
  pages   = {105030},
  year    = {2026}
}

@article{dimitrievska2021,
  author  = {Dimitrievska, Vesna and Pittino, Federico and Muehleisen, Wolfgang and Diewald, Nicole and Hilweg, Markus and Montvay, Andr{\`a}s and Hirschl, Christina},
  title   = {Statistical Methods for Degradation Estimation and Anomaly Detection in Photovoltaic Plants},
  journal = {Sensors},
  volume  = {21},
  number  = {11},
  pages   = {3733},
  year    = {2021},
  doi     = {10.3390/s21113733}
}

@article{kunaifi2020,
  author  = {Kunaifi, Kunaifi and Reinders, Ang{\`e}le and Lindig, Sascha and Jaeger, Magnus and Moser, David},
  title   = {Operational Performance and Degradation of {PV} Systems Consisting of Six Technologies in Three Climates},
  journal = {Applied Sciences},
  volume  = {10},
  number  = {16},
  pages   = {5412},
  year    = {2020},
  doi     = {10.3390/app10165412}
}

@inproceedings{copper2016,
  author    = {Copper, J. K. and Jongjenkit, K. and Bruce, A. G.},
  title     = {Calculation of {PV} System Degradation Rates in a Hot Dry Climate},
  booktitle = {Proc. Asia-Pacific Solar Research Conference (APVI)},
  address   = {Canberra, Australia},
  year      = {2016}
}

@article{jordan2013,
  author  = {Jordan, Dirk C. and Kurtz, Sarah R.},
  title   = {Photovoltaic Degradation Rates---An Analytical Review},
  journal = {Progress in Photovoltaics: Research and Applications},
  volume  = {21},
  number  = {1},
  pages   = {12--29},
  year    = {2013},
  doi     = {10.1002/pip.1182}
}

@article{jordan2018,
  author  = {Jordan, Dirk C. and Deline, Chris and Kurtz, Sarah R. and Kimball, Gregory M. and Anderson, Mike},
  title   = {Robust {PV} Degradation Methodology and Application},
  journal = {IEEE Journal of Photovoltaics},
  volume  = {8},
  number  = {2},
  pages   = {525--531},
  year    = {2018},
  doi     = {10.1109/JPHOTOV.2017.2779779}
}

@article{arifeen2024,
  author  = {Arifeen, Murshedul and Petrovski, Andrei and Hasan, Md Junayed and Noman, Khandaker and Navid, Wasib Ul and Haruna, Auwal},
  title   = {Graph-Variational Convolutional Autoencoder-Based Fault Detection and Diagnosis for Photovoltaic Arrays},
  journal = {Machines},
  volume  = {12},
  number  = {12},
  pages   = {894},
  year    = {2024},
  doi     = {10.3390/machines12120894}
}

@article{dairi2020,
  author  = {Dairi, Abdelkader and Harrou, Fouzi and Sun, Ying and Khadraoui, Sofiane},
  title   = {Short-Term Forecasting of Photovoltaic Solar Power Production Using Variational Auto-Encoder Driven Deep Learning Approach},
  journal = {Applied Sciences},
  volume  = {10},
  number  = {23},
  pages   = {8400},
  year    = {2020},
  doi     = {10.3390/app10238400}
}

@article{lin2025,
  author  = {Lin, Zinan and Zhou, Qi and Wang, Zhe and Wang, Ce and Bookhart, Davis Boyd and Leung-Shea, Marcus},
  title   = {A high-resolution three-year dataset supporting rooftop photovoltaics ({PV}) generation analytics},
  journal = {Scientific Data},
  volume  = {12},
  number  = {1},
  pages   = {63},
  year    = {2025},
  doi     = {10.1038/s41597-025-04397-y}
}

@article{chen2022,
  author  = {Chen, Yongbao and Xu, Junjie},
  title   = {Solar and wind power data from the {C}hinese {S}tate {G}rid Renewable Energy Generation Forecasting Competition},
  journal = {Scientific Data},
  volume  = {9},
  pages   = {577},
  year    = {2022},
  doi     = {10.1038/s41597-022-01696-6}
}

@article{yao2021,
  author  = {Yao, Tiechui and Wang, Jue and Wu, Haoyan and Zhang, Pei and Li, Shigang and Wang, Yangang and Chi, Xuebin and Shi, Min},
  title   = {A photovoltaic power output dataset: Multi-source photovoltaic power output dataset with {P}ython toolkit},
  journal = {Solar Energy},
  volume  = {230},
  pages   = {122--130},
  year    = {2021},
  doi     = {10.1016/j.solener.2021.09.050}
}

@inproceedings{ke2017,
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title     = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017},
  pages     = {3146--3154}
}

@inproceedings{chen2016,
  author    = {Chen, Tianqi and Guestrin, Carlos},
  title     = {{XGBoost}: A Scalable Tree Boosting System},
  booktitle = {Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining},
  pages     = {785--794},
  year      = {2016},
  doi       = {10.1145/2939672.2939785}
}

@inproceedings{lundberg2017,
  author    = {Lundberg, Scott M. and Lee, Su-In},
  title     = {A Unified Approach to Interpreting Model Predictions},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}

@article{holmgren2018,
  author  = {Holmgren, William F. and Hansen, Clifford W. and Mikofski, Mark A.},
  title   = {pvlib python: a python package for modeling solar energy systems},
  journal = {Journal of Open Source Software},
  volume  = {3},
  number  = {29},
  pages   = {884},
  year    = {2018},
  doi     = {10.21105/joss.00884}
}

@article{ineichen2002,
  author  = {Ineichen, Pierre and Perez, Richard},
  title   = {A new airmass independent formulation for the {L}inke turbidity coefficient},
  journal = {Solar Energy},
  volume  = {73},
  number  = {3},
  pages   = {151--157},
  year    = {2002},
  doi     = {10.1016/S0038-092X(02)00045-2}
}

@inproceedings{liu2008,
  author    = {Liu, Fei Tony and Ting, Kai Ming and Zhou, Zhi-Hua},
  title     = {Isolation Forest},
  booktitle = {Proc. 8th IEEE Int. Conf. Data Mining (ICDM)},
  pages     = {413--422},
  year      = {2008},
  doi       = {10.1109/ICDM.2008.17}
}

@techreport{king2004,
  author      = {King, David L. and Boyson, William E. and Kratochvil, Jay A.},
  title       = {Photovoltaic Array Performance Model},
  institution = {Sandia National Laboratories},
  number      = {SAND2004-3535},
  address     = {Albuquerque, NM, USA},
  year        = {2004}
}

@article{dejesus2026,
  author  = {de Jesus, C. D. and Ferreira, R. N. and de Aguiar, E. P.},
  title   = {{BR-PVGen}---The {B}razilian Photovoltaic Generation Dataset},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {161563--161577},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3744444}
}

@article{vangompel2022,
  author  = {Van Gompel, Jonas and Spina, Domenico and Develder, Chris},
  title   = {Satellite based fault diagnosis of photovoltaic systems using recurrent neural networks},
  journal = {Applied Energy},
  volume  = {305},
  pages   = {117874},
  year    = {2022},
  doi     = {10.1016/j.apenergy.2021.117874}
}

@inproceedings{wan2026,
  author    = {Wan, Meng and Gao, Kaipeng and Wang, Jue and Fang, Siyan and Miao, Xue and Zhang, Pufen and Chang, Sijie and Shi, Peng and Wang, Yangang and Zhao, Zhenbing},
  title     = {{PhysTrans}: A Physics-Aware Transferable Framework for Global Cold-Start Photovoltaic Forecasting},
  booktitle = {Proc. 35th Int. Joint Conf. Artificial Intelligence (IJCAI)},
  pages     = {7464--7473},
  year      = {2026},
  doi       = {10.24963/ijcai.2026/830}
}

@article{guneser2027,
  author  = {G{\"u}ne{\c{s}}er, Muhammet Tahir and G{\"u}ltekin, Fatih},
  title   = {A reference-aware digital twin for rooftop photovoltaic irradiance quality control and peer-referenced sensing},
  journal = {Solar Energy},
  volume  = {321},
  pages   = {115304},
  year    = {2027},
  doi     = {10.1016/j.solener.2026.115304}
}

@article{alcaniz2022,
  author  = {Alca{\~n}iz, Alba and Nikam, Maitheli M. and Snow, Yitzi and Isabella, Olindo and Ziar, Hesan},
  title   = {Photovoltaic system monitoring and fault detection using peer systems},
  journal = {Progress in Photovoltaics: Research and Applications},
  volume  = {30},
  number  = {9},
  pages   = {1072--1086},
  year    = {2022},
  doi     = {10.1002/pip.3558}
}

@inproceedings{leloux2014,
  author    = {Leloux, Jonathan and Narvarte, Luis and Luna, Alberto and Desportes, Adrien},
  title     = {Automatic fault detection on {BIPV} systems without solar irradiation data},
  booktitle = {Proc. 29th European Photovoltaic Solar Energy Conf. (EU PVSEC)},
  address   = {Amsterdam, The Netherlands},
  year      = {2014}
}

@article{lei2018,
  author  = {Lei, Jing and G'Sell, Max and Rinaldo, Alessandro and Tibshirani, Ryan J. and Wasserman, Larry},
  title   = {Distribution-Free Predictive Inference for Regression},
  journal = {Journal of the American Statistical Association},
  volume  = {113},
  number  = {523},
  pages   = {1094--1111},
  year    = {2018}
}

@article{kunsch1989,
  author  = {K{\"u}nsch, Hans R.},
  title   = {The Jackknife and the Bootstrap for General Stationary Observations},
  journal = {The Annals of Statistics},
  volume  = {17},
  number  = {3},
  pages   = {1217--1241},
  year    = {1989}
}

@misc{astm2848,
  title        = {{ASTM E2848-13}: Standard Test Method for Reporting Photovoltaic Non-Concentrator System Performance},
  organization = {ASTM International},
  year         = {2013}
}

@misc{ember2026pk,
  author       = {Jones, Dave},
  title        = {The solarisation of {P}akistan's energy economy},
  howpublished = {Ember, London, UK, \url{https://ember-energy.org/latest-insights/the-solarisation-of-pakistans-energy-economy/}},
  year         = {2026},
  note         = {25 Jun. 2026; accessed Nov. 2026}
}

@misc{nasapower,
  author       = {{NASA Langley Research Center}},
  title        = {{POWER}: Prediction of Worldwide Energy Resources, hourly {API}},
  howpublished = {\url{https://power.larc.nasa.gov}},
  note         = {Accessed: Nov. 2026},
  year         = {2026}
}

@misc{esmap,
  author       = {{World Bank and ESMAP}},
  title        = {Pakistan solar radiation measurement data},
  howpublished = {\url{https://energydata.info/dataset/pakistan-solar-radiation-measurement-data}},
  note         = {Accessed: Nov. 2026},
  year         = {2026}
}

@article{bishop1995,
  author  = {Bishop, Chris M.},
  title   = {Training with Noise is Equivalent to {T}ikhonov Regularization},
  journal = {Neural Computation},
  volume  = {7},
  number  = {1},
  pages   = {108--116},
  year    = {1995}
}

@article{hochreiter1997,
  author  = {Hochreiter, Sepp and Schmidhuber, J{\"u}rgen},
  title   = {Long Short-Term Memory},
  journal = {Neural Computation},
  volume  = {9},
  number  = {8},
  pages   = {1735--1780},
  year    = {1997}
}

@inproceedings{vaswani2017,
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  title     = {Attention is All you Need},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017},
  pages     = {5998--6008}
}

@article{breiman2001,
  author  = {Breiman, Leo},
  title   = {Random Forests},
  journal = {Machine Learning},
  volume  = {45},
  number  = {1},
  pages   = {5--32},
  year    = {2001}
}

@misc{openmeteo,
  author       = {{Open-Meteo}},
  title        = {Historical Weather {API}},
  howpublished = {\url{https://open-meteo.com}},
  note         = {Accessed: Nov. 2026},
  year         = {2026}
}

@misc{nepra2026netbilling,
  author       = {{Profit (Pakistan Today)}},
  title        = {Pakistan's power regulator ends net metering for new solar consumers, shifts to net billing model},
  howpublished = {\url{https://profit.pakistantoday.com.pk/2026/02/10/pakistans-power-regulator-ends-net-metering-for-solar-consumers-shifts-to-net-billing-model}},
  year         = {2026},
  note         = {10 Feb. 2026; accessed Nov. 2026}
}

@misc{nepra2026tariff,
  author       = {{The Express Tribune}},
  title        = {{NEPRA} leaves end-consumer tariff unchanged nationwide},
  howpublished = {\url{https://tribune.com.pk/story/2586812/nepra-leaves-end-consumer-tariff-unchanged}},
  year         = {2026},
  note         = {13 Jan. 2026; accessed Nov. 2026}
}

@misc{pvprice2026,
  author       = {{Daily Times}},
  title        = {Solar system prices drop in {L}ahore as rooftop surge reshapes power demand},
  howpublished = {\url{https://dailytimes.com.pk/1410698/solar-system-prices-drop-in-lahore-as-rooftop-surge-reshapes-power-demand/}},
  year         = {2025},
  note         = {accessed Nov. 2026}
}

@misc{openmeteoprev,
  author       = {{Open-Meteo}},
  title        = {Previous Model Runs {API}},
  howpublished = {\url{https://open-meteo.com/en/docs/previous-runs-api}},
  year         = {2026},
  note         = {accessed Nov. 2026}
}

@inproceedings{prokhorenkova2018,
  author    = {Prokhorenkova, Liudmila and Gusev, Gleb and Vorobev, Aleksandr and Dorogush, Anna Veronika and Gulin, Andrey},
  title     = {{CatBoost}: unbiased boosting with categorical features},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {31},
  year      = {2018},
  pages     = {6638--6648}
}

@article{geurts2006,
  author  = {Geurts, Pierre and Ernst, Damien and Wehenkel, Louis},
  title   = {Extremely randomized trees},
  journal = {Machine Learning},
  volume  = {63},
  number  = {1},
  pages   = {3--42},
  year    = {2006},
  doi     = {10.1007/s10994-006-6226-1}
}

@misc{jiang2023,
  author       = {Jiang, Xuetao and Jiang, Meiyu and Zhou, Qingguo},
  title        = {Day-Ahead {PV} Power Forecasting Based on {MSTL-TFT}},
  howpublished = {arXiv preprint arXiv:2301.05911},
  year         = {2023},
  doi          = {10.48550/arXiv.2301.05911}
}

@article{elnosh2025,
  author  = {Elnosh, Ammar and Calais, Martina and Parlevliet, David},
  title   = {A systematic literature review of digital twin research for photovoltaic systems: Trends, challenges, and opportunities},
  journal = {Renewable and Sustainable Energy Reviews},
  volume  = {226},
  pages   = {116326},
  year    = {2025},
  doi     = {10.1016/j.rser.2025.116326}
}

@article{angelova2024,
  author  = {Angelova, Dorotea Dimitrova and Carmona Fern{\'a}ndez, Diego and Calder{\'o}n Godoy, Manuel and {\'A}lvarez Moreno, Juan Antonio and Gonz{\'a}lez Gonz{\'a}lez, Juan F{\'e}lix},
  title   = {A Review on Digital Twins and Its Application in the Modeling of Photovoltaic Installations},
  journal = {Energies},
  volume  = {17},
  number  = {5},
  pages   = {1227},
  year    = {2024},
  doi     = {10.3390/en17051227}
}

@article{yuan2024,
  author  = {Yuan, Jiang and Ma, Jieming and Tian, Zhongbei and Man, Ka Lok},
  title   = {Digital Twin Integration With Data Fusion for Enhanced Photovoltaic System Management: A Systematic Literature Review},
  journal = {IEEE Open Journal of Power Electronics},
  volume  = {5},
  pages   = {1045--1058},
  year    = {2024},
  doi     = {10.1109/OJPEL.2024.3422021}
}

@article{renkema2024sea,
  author  = {Renkema, Yvet and Visser, Lennard and AlSkaif, Tarek},
  title   = {Enhancing the reliability of probabilistic {PV} power forecasts using conformal prediction},
  journal = {Solar Energy Advances},
  volume  = {4},
  pages   = {100059},
  year    = {2024},
  doi     = {10.1016/j.seja.2024.100059}
}

@article{renkema2024epsr,
  author  = {Renkema, Yvet and Brinkel, Nico and AlSkaif, Tarek},
  title   = {Conformal prediction for stochastic decision-making of {PV} power in electricity markets},
  journal = {Electric Power Systems Research},
  volume  = {234},
  pages   = {110750},
  year    = {2024},
  doi     = {10.1016/j.epsr.2024.110750}
}

@article{olayiwola2025,
  author  = {Olayiwola, Olufemi and Cali, Umit and Elsden, Miles and Yadav, Poonam},
  title   = {Enhanced Solar Photovoltaic System Management and Integration: The Digital Twin Concept},
  journal = {Solar},
  volume  = {5},
  number  = {1},
  pages   = {7},
  year    = {2025},
  doi     = {10.3390/solar5010007}
}

@techreport{ieapvps2026dt,
  author      = {{IEA PVPS Task 13}},
  title       = {Digitalisation and Digital Twins in Photovoltaic Systems},
  institution = {International Energy Agency Photovoltaic Power Systems Programme},
  number      = {IEA-PVPS T13-34:2026},
  year        = {2026},
  doi         = {10.69766/RMPH3089}
}

@article{campos2023,
  author  = {Campos, Laura and Wilbert, Stefan and Carballo, Jos{\'e} and Meyer zu K{\"o}cker, Juliane and Wolfertstetter, Fabian and La Casa, Jos{\'e} and Borg, Erik and Schmidt, Karsten and Zarzalejo, Luis F. and Fern{\'a}ndez-Garc{\'i}a, Ar{\'a}nzazu and Norde Santos, Fernanda and Garc{\'i}a, Gin{\'e}s},
  title   = {Autonomous measurement system for photovoltaic and radiometer soiling losses},
  journal = {Progress in Photovoltaics: Research and Applications},
  volume  = {31},
  number  = {12},
  pages   = {1336--1349},
  year    = {2023},
  doi     = {10.1002/pip.3650}
}

@article{li2024caee,
  author  = {Li, Shoujiang and Wang, Jianzhou and Zhang, Hui and Liang, Yong},
  title   = {Solar photovoltaic power forecasting system with online manner based on adaptive mode decomposition and multi-objective optimization},
  journal = {Computers and Electrical Engineering},
  volume  = {118},
  pages   = {109407},
  year    = {2024},
  doi     = {10.1016/j.compeleceng.2024.109407}
}

@article{yang2025caee,
  author  = {Yang, Kuo and Cai, Yanjie and Cheng, Jinrun},
  title   = {A deep learning model based on multi-attention mechanism and gated recurrent unit network for photovoltaic power forecasting},
  journal = {Computers and Electrical Engineering},
  volume  = {123},
  pages   = {110250},
  year    = {2025},
  doi     = {10.1016/j.compeleceng.2025.110250}
}

@article{diebold1995,
  author  = {Diebold, Francis X. and Mariano, Roberto S.},
  title   = {Comparing predictive accuracy},
  journal = {Journal of Business \& Economic Statistics},
  year    = {1995},
  volume  = {13},
  number  = {3},
  pages   = {253--263},
  doi     = {10.1080/07350015.1995.10524599}
}

@article{harvey1997,
  author  = {Harvey, David and Leybourne, Stephen and Newbold, Paul},
  title   = {Testing the equality of prediction mean squared errors},
  journal = {International Journal of Forecasting},
  year    = {1997},
  volume  = {13},
  number  = {2},
  pages   = {281--291},
  doi     = {10.1016/S0169-2070(96)00719-4}
}

@article{benjamini1995,
  author  = {Benjamini, Yoav and Hochberg, Yosef},
  title   = {Controlling the false discovery rate: a practical and powerful approach to multiple testing},
  journal = {Journal of the Royal Statistical Society: Series B (Methodological)},
  year    = {1995},
  volume  = {57},
  number  = {1},
  pages   = {289--300},
  doi     = {10.1111/j.2517-6161.1995.tb02031.x}
}
'''

# ====================================================================================================
# journal/sec12.tex
# ====================================================================================================
FILES['journal/sec12.tex'] = r'''
\section{Introduction}
\label{sec:intro}
Accurate prediction of photovoltaic (PV) power underlies most operational decisions around a PV system: scheduling loads and batteries, trading or self-consuming the energy, and recognizing when a system produces less than it should. The need grows fastest where monitoring is weakest. In Pakistan, for example, distributed solar supplied an estimated 28\% of electricity generation in the 2025 fiscal year, mostly from rooftops that the grid operator does not observe~\cite{ember2026pk}.

Such systems are harder to predict than a monitored plant. Published models are usually trained and tested at one site with years of data, whereas a new rooftop has a few days. Most rooftops have no irradiance sensor, so the model has to run on online weather. Where a sensor exists, it can become soiled, lose its calibration or drift~\cite{campos2023}, and its errors pass into every prediction that uses it~\cite{guneser2027}. A model trained once also falls out of date as shading, soiling and the modules change.

In this paper, a \textit{digital twin} is a virtual counterpart of one PV system that is updated continuously from the system's measured power and weather and that provides the expected behaviour of the system now and ahead, together with its uncertainty and the state of its sensors~\cite{olayiwola2025,ieapvps2026dt}. The twin informs operation but does not act on the system; in taxonomies that reserve ``digital twin'' for bidirectional coupling, it is a digital shadow. Predicting the current power may seem unnecessary when the inverter already meters it, but the metered value cannot say what the system \textit{should} produce. The expected power is the reference for loss and fault detection, it replaces the measurement when a logger fails, and the same model, driven by weather forecasts, gives the power ahead. Everything else in the twin rests on how well it predicts the power under the current weather.

Earlier work has addressed parts of this problem. Transfer learning and physics-informed models forecast new plants with little data~\cite{wan2026,bak2025}; satellite weather~\cite{vangompel2022} and neighbouring systems~\cite{leloux2014,alcaniz2022} replace on-site sensors; and a reference-aware twin checks the irradiance sensor before it is used~\cite{guneser2027}. Two questions remain open. The first is whether one model can start at a new site from metadata, keep itself up to date from the measured power, give calibrated intervals and forecast the day ahead, and do so on many real systems rather than one. The second is which sensor errors such a model can absorb by itself, and which ones require an explicit sensor-health layer. This paper addresses four research questions:
\begin{description}
\item[RQ1] How accurately does the twin predict the current power at commissioning, with weeks of data and with one year of data, is it significantly better than standard baselines, and does the accuracy hold across years?
\item[RQ2] Are its prediction intervals calibrated, overall and conditional on the hour and the sky condition?
\item[RQ3] Which pyranometer errors does self-tuning absorb, which ones need the sensor-health layer, and what does the layer cost when the sensor is healthy?
\item[RQ4] How accurate are the twin's forecasts up to 24~h ahead, and how accurate is the twin without any on-site sensor?
\end{description}

The contribution lies in the combination and in its evaluation rather than in a new learner. Each component covers a failure mode of the others: the physics core covers the cold start, the learned correction covers site effects that physics cannot know, self-tuning covers slow change, online weather covers a faulty or missing sensor, and numerical weather prediction (NWP) covers the future. The contributions are:
\begin{enumerate}
\item a physics-informed twin with hourly self-tuning and adaptive conformal intervals that is usable from commissioning (Sections~\ref{sec:physics}--\ref{sec:selftune}). Its learner, a physics-residual Extra Trees, was chosen on a validation fold over six other learners, their mean and a stacked ensemble; the stacked ensemble is reported only as an ablation. Without training data it predicted the monthly energy within a median 0.5--1.1\%, after one year within 0.2--0.9\%, its 80\% intervals covered 79--80\% of hours, and in Diebold--Mariano tests it was significantly more accurate than all eight baselines in Australia and than six or seven of them at the other two sites (RQ1, RQ2);
\item an experimental separation of pyranometer errors into those that self-tuning absorbs (offsets, drift, soiling, levelling errors) and those that need a sensor-health layer (noise, spikes, frozen readings, gaps and a real station failure), with the gain and the cost of the layer: it about halved the hourly nRMSE under heavy noise, cut it from 9.2 to 2.9\% during a real station failure, and cost 0.2--1.3 points with a healthy sensor (Section~\ref{sec:health}; RQ3);
\item an evaluation protocol that selects the learner on a validation fold, confirms it on a locked test with later data, uses only forecasts issued before the prediction time, and reports day-block bootstrap intervals and Diebold--Mariano tests on 67 systems in three climates (Sections~\ref{sec:data} and~\ref{sec:results}).
\end{enumerate}

Section~\ref{sec:related} reviews related work, Section~\ref{sec:twin} describes the twin, Section~\ref{sec:data} the data and the evaluation protocol, Section~\ref{sec:results} answers the research questions in order, and Section~\ref{sec:discussion} discusses deployment and limitations. Table~\ref{tab:nomen} lists the abbreviations and symbols.

\begin{table*}[!t]
\caption{Abbreviations and main symbols.}
\label{tab:nomen}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}p{4.9cm}>{\raggedright\arraybackslash}p{1.3cm}>{\raggedright\arraybackslash}p{4.9cm}}
\toprule
ACI & adaptive conformal inference & $y_t$ & measured power, fraction of nameplate \\
DKASC & Desert Knowledge Australia Solar Centre & $y^{\mathrm{ph}}_t$, $y^{\mathrm{cs}}_t$ & physics-based expected power; same under clear sky \\
GHI & global horizontal irradiance & $\hat y_t$ & twin prediction of the power \\
nMAE & normalized mean absolute error & $G_t$, $T_{c,t}$ & plane-of-array irradiance; cell temperature \\
nRMSE & normalized root mean square error & $\beta$ & temperature coefficient of power \\
DM & Diebold--Mariano test & $\lambda$ & first-week scale factor \\
NWP & numerical weather prediction & $c_t$ & self-tuning factor \\
PLR & performance loss rate (\%/year) & $k_t$, $\kappa_t$ & clearness index; clear-sky index of power \\
RUL & remaining useful life & $\alpha_t$, $\eta$ & ACI miscoverage level; ACI step size \\
SNR & signal-to-noise ratio (dB) & $w_t$, $\tau$ & sensor weight; switching threshold \\
SOH & state of health & $\delta$, $n_r$ & recalibration band; recalibration window (days) \\
NI & noise injection (training) & & \\
\bottomrule
\end{tabular}
\end{table*}

\section{Related work}
\label{sec:related}
\textit{Prediction and transfer.} Public datasets that pair PV power with on-site weather are few~\cite{yao2021,lin2025,dejesus2026}, and most estimation and forecasting studies train and test at one site. DKASC in Alice Springs is the most widely used benchmark: Song \textit{et al.}~\cite{song2025} combined attention-enhanced recurrent networks with natural gradient boosting for probabilistic 5-min-ahead forecasts on three of its arrays, Jiang \textit{et al.}~\cite{jiang2025} proposed a weather-conditioned attention network, and Bak \textit{et al.}~\cite{bak2025} transferred deep forecasters across continents with DKASC among the sources. PhysTrans~\cite{wan2026} paired a clear-sky constraint with satellite cloud images to forecast new plants with little or no local data. Recent studies in this journal decompose the power series to suppress its high-frequency noise before learning~\cite{li2024caee} or add attention to recurrent forecasters~\cite{yang2025caee}; both improve the learner, and neither uses a second source of weather data when the irradiance sensor fails. Gradient boosting~\cite{ke2017,chen2016,prokhorenkova2018}, randomized trees~\cite{breiman2001,geurts2006} and recurrent or attention-based networks~\cite{hochreiter1997,vaswani2017} are the usual learners.

\textit{Digital twins and uncertainty.} Digital twins of PV systems are still at an early stage: a systematic review found 61 peer-reviewed studies~\cite{elnosh2025}, and other reviews name data fusion as the key enabling technology~\cite{yuan2024,angelova2024,ieapvps2026dt}. Conformal prediction turns point forecasts of PV power into intervals with coverage guarantees~\cite{renkema2024sea,renkema2024epsr}; these studies calibrate on a fixed period, whereas a twin in operation needs intervals that stay calibrated under drift, which adaptive conformal inference provides~\cite{gibbs2021}.

\textit{Monitoring without reliable sensors.} Van Gompel \textit{et al.}~\cite{vangompel2022} diagnosed simulated faults from satellite weather and inverter data. Performance-to-peers~\cite{leloux2014} and peer-system methods~\cite{alcaniz2022} replace the irradiance sensor with neighbouring systems, which an isolated rooftop does not have. G\"une\c{s}er and G\"ultekin~\cite{guneser2027} showed that irradiance quality control should precede twin deployment and added a peer-referenced fallback. Robustness to input noise is usually obtained by training with noise, which acts as a regularizer~\cite{bishop1995}. Long-term performance loss is estimated with the year-on-year method~\cite{jordan2018}, which itself relies on a stable irradiance reference.

Table~\ref{tab:related} compares the scope of the closest studies, including the data on which each was evaluated.

\begin{table*}[!t]
\caption{Scope of closely related studies. \checkmark: main focus; $\circ$: partly addressed; --: outside the study's scope.}
\label{tab:related}
\centering
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{1.9cm}ccccccc}
\toprule
Study & Evaluation data & Horizon & \makecell{Without\\on-site sensor} & \makecell{New site,\\little data} & \makecell{Fore-\\casting} & \makecell{Prediction\\intervals} & \makecell{Sensor faults\\and noise} & \makecell{Self-\\tuning} & \makecell{Several\\climates} \\
\midrule
Van Gompel \textit{et al.}~\cite{vangompel2022} & simulated PV system, satellite weather & now (diagnosis) & \checkmark & -- & -- & -- & -- & -- & -- \\
Song \textit{et al.}~\cite{song2025} & 3 DKASC arrays & 5 min & -- & -- & \checkmark & \checkmark & -- & -- & -- \\
Bak \textit{et al.}~\cite{bak2025} & large multi-continent datasets & ahead (forecast) & -- & \checkmark & \checkmark & -- & -- & -- & \checkmark \\
PhysTrans~\cite{wan2026} & global datasets, satellite images & ahead (forecast) & \checkmark & \checkmark & \checkmark & -- & -- & -- & \checkmark \\
G\"une\c{s}er and G\"ultekin~\cite{guneser2027} & rooftop PV & now (monitoring) & $\circ$ & -- & -- & -- & \checkmark & -- & -- \\
This work & 67 systems, 3 sites/climates; NWP at 1 site & now, 1--24 h & \checkmark & \checkmark & $\circ$ & \checkmark & \checkmark & \checkmark & \checkmark \\
\bottomrule
\end{tabular}}
\end{table*}
'''

# ====================================================================================================
# journal/sec34.tex
# ====================================================================================================
FILES['journal/sec34.tex'] = r'''
\section{Digital twin}
\label{sec:twin}
Fig.~\ref{fig:arch} shows the twin and the failure mode that each layer covers. The twin accepts live or logged sensor data, online weather for any latitude and longitude (Open-Meteo~\cite{openmeteo} or NASA POWER~\cite{nasapower}), NWP forecasts and the inverter power. For each system it produces the predicted power now with an 80\% prediction interval, forecasts 1, 6 and 24~h ahead, the state of the irradiance sensor and the model in use, deviation alerts, and the long-term performance loss. Every operation uses only data available at the time of prediction: all trailing windows cover the hours $s<t$.

\begin{figure*}[!t]
\centering
\definecolor{oiB}{HTML}{0072B2}\definecolor{oiO}{HTML}{E69F00}\definecolor{oiG}{HTML}{009E73}\definecolor{oiV}{HTML}{CC79A7}\definecolor{oiS}{HTML}{56B4E9}\definecolor{oiR}{HTML}{D55E00}
\begin{tikzpicture}[font=\footnotesize, node distance=2.4mm,
  b/.style={draw, rounded corners=1.5pt, align=center, minimum height=6mm, inner sep=2.5pt, text width=#1},
  b/.default=28mm, arr/.style={-{Stealth[length=1.6mm]}, semithick},
  ctl/.style={-{Stealth[length=1.6mm]}, semithick, dashed, draw=oiR},
  trn/.style={-{Stealth[length=1.6mm]}, semithick, dotted, draw=oiV},
  fm/.style={font=\scriptsize\itshape, text width=30mm, align=left, anchor=west, text=black!70},
  lay/.style={draw=black!30, dashed, rounded corners=2pt, inner sep=2mm}]
\node[b=26mm, fill=oiS!20] (s1) {On-site sensors\\(live or logged)};
\node[b=26mm, fill=oiS!20, right=2mm of s1] (s2) {Online weather\\(latitude, longitude)};
\node[b=26mm, fill=oiS!20, right=2mm of s2] (s3) {Inverter power,\\NWP forecasts};
\node[b=84mm, fill=oiO!18, below=5mm of s2] (sh) {Sensor health: recalibration, spike/freeze/gap repair, noise-weighted fusion, sensor weight $w_t$};
\node[b=84mm, fill=oiB!12, below=of sh] (ph) {Physics core: sun position, transposition, cell temperature, expected power; first-week scale $\lambda$};
\node[b=84mm, fill=oiB!12, below=of ph] (ml) {Learned correction: clean-trained Extra Trees $\;|\;$ noise-robust ensemble};
\node[b=84mm, fill=oiB!12, below=of ml] (st) {Self-tuning $c_t$ from measured power; adaptive conformal intervals; forecasting layer (1--24 h)};
\node[fm, right=4mm of sh] {covers a faulty, noisy or missing sensor};
\node[fm, right=4mm of ph] {covers the cold start (no training data)};
\node[fm, right=4mm of ml] {covers site effects (shading, clipping)};
\node[fm, right=4mm of st] {covers slow change; uncertainty; the future};
\node[b=14.6mm, fill=oiG!15, below=5mm of st.south west, anchor=north west] (f1) {Power now\\P10--P90};
\node[b=14.6mm, fill=oiG!15, right=1.6mm of f1] (f2) {Forecast\\+1/6/24 h};
\node[b=14.6mm, fill=oiG!15, right=1.6mm of f2] (f3) {Sensor\\status};
\node[b=14.6mm, fill=oiG!15, right=1.6mm of f3] (f4) {Alerts,\\event log};
\node[b=14.6mm, fill=oiG!15, right=1.6mm of f4] (f5) {PLR,\\SOH};
\draw[arr] (s1) -- (sh.north -| s1); \draw[arr] (s2) -- (sh.north -| s2);
\draw[arr] (s3.south) -- ++(0,-2.2mm) -| ($(st.east)+(2mm,0)$) -- (st.east);
\draw[arr] (sh) -- (ph); \draw[arr] (ph) -- (ml); \draw[arr] (ml) -- (st);
\draw[ctl] ($(sh.west)+(0,-0.5mm)$) -- ++(-5mm,0) |- (ml.west) node[pos=0.25, left, font=\scriptsize, text=oiR] {$w_t\gtrless\tau$};
\draw[trn] ($(st.west)+(0,1mm)$) -- ++(-9mm,0) |- ($(ml.west)+(0,1.5mm)$) node[pos=0.25, left, font=\scriptsize, text=oiV] {retrain};
\foreach \n in {f1,f2,f3,f4,f5} \draw[arr] (st.south -| \n) -- (\n);
\begin{scope}[on background layer]
\node[lay, fit=(s1)(s3), label={[font=\footnotesize\itshape]left:Inputs}] {};
\node[lay, fit=(f1)(f5), label={[font=\footnotesize\itshape]left:Outputs}] {};
\end{scope}
\end{tikzpicture}
\caption{Architecture of the digital twin and the failure mode covered by each layer. Solid arrows: data flow; dashed: control (the sensor weight $w_t$ selects the clean-trained or the noise-robust ensemble); dotted: training only (periodic retraining). The measured power also drives the self-tuning, the intervals, the alerts and the degradation estimate.}
\label{fig:arch}
\end{figure*}

\subsection{Physics core}
\label{sec:physics}
pvlib~\cite{holmgren2018} takes GHI, air temperature, wind speed (\SI{1}{m/s} if missing) and the system metadata. It computes the sun position, the Ineichen clear-sky GHI~\cite{ineichen2002}, the diffuse fraction (Erbs model if DHI is not measured), the plane-of-array irradiance $G$ (Hay--Davies model, for fixed, single-axis and dual-axis mounts) and the cell temperature $T_c$ (Sandia model~\cite{king2004}). The expected power, as a fraction of nameplate, is
\begin{equation}
y^{\mathrm{ph}}_t=\frac{G_t}{1000}\left[1+\beta\,(T_{c,t}-25)\right](1-L),
\label{eq:phys}
\end{equation}
where $\beta$ is the temperature coefficient of the module technology and $L=0.14$ covers wiring, inverter and mismatch losses. The core needs no training data, so the twin produces a prediction from the first hour of operation. Real systems differ in sensor calibration, DC/AC ratio and true nameplate, so each system receives a scale factor $\lambda$, the median of $y_t/y^{\mathrm{ph}}_t$ over clear, high-sun hours of its first week. During that first week the unscaled core is used.

\subsection{Learned correction}
\label{sec:learned}
With local data, a learned correction is added to the scaled physics output. Seven candidate learners were compared. Four are physics-residual models (LightGBM~\cite{ke2017}, CatBoost~\cite{prokhorenkova2018}, XGBoost~\cite{chen2016} and Extra Trees~\cite{geurts2006}) that learn the residual $y_t-y^{\mathrm{ph}}_t$ of Eq.~(\ref{eq:phys}) from the physics features ($y^{\mathrm{ph}}_t$, $G_t$, GHI, $k_t$, diffuse fraction, $T_c$, air temperature, $\cos\theta_z$, angle of incidence) plus clock hour and season. The others are a physics-only hybrid without time features, which also serves as the transferable model for new sites, a black-box LightGBM on GHI, $k_t$, temperature, $\cos\theta_z$ and clock hour, and a multilayer perceptron (MLP). The mean of the seven and a stacked ensemble with non-negative least-squares weights were compared as well. On a forward-chained validation fold inside the training year (Section~\ref{sec:data}), the physics-residual Extra Trees was the most accurate candidate at all three sites, so it became the twin's learner. The stacked ensemble is kept as an ablation. Seasonal terms are used only when the training data cover a full year. The noise-robust variant used under a failing sensor is an ensemble of LightGBM and MLP models that also receive the online GHI and temperature and are trained with noise injection: every training row is duplicated with Gaussian noise on GHI and temperature at a random signal-to-noise ratio between 2 and 20~dB~\cite{bishop1995}. Supplementary Table~S15 lists all settings.

\subsection{Self-tuning and prediction intervals}
\label{sec:selftune}
In operation, the twin corrects itself every hour from the measured power. The prediction is
\begin{equation}
\begin{aligned}\hat y_t &= c_t\,\hat y^{\mathrm{st}}_t, \qquad c_t = \frac{\sum_{s\in\mathcal{W}_t} y_s}{\sum_{s\in\mathcal{W}_t}\hat y^{\mathrm{st}}_s},\\ \mathcal{W}_t&=\{s:\ t-168\le s<t,\ \hat y^{\mathrm{st}}_s>0.1\},\end{aligned}
\label{eq:selftune}
\end{equation}
where $\hat y^{\mathrm{st}}_t$ is the output of the static model and $s$ counts hours, so that $\mathcal{W}_t$ holds the hours of the past seven days, before $t$, with a prediction above 10\% of nameplate. The factor $c_t$ is limited to 0.7--1.3. In operation the learner could also be retrained from time to time on the data received so far. The experiments train it only once, so the reported errors do not include this benefit. For deviation alerts the twin compares the measured power with a frozen copy of the model, because a model that adapts continuously would gradually learn faults away.

The 80\% prediction interval is built from the twin's own recent errors. For each hour, the 10th and 90th percentiles of the relative residuals $(y_s-\hat y_s)/\hat y_s$ over the past 14 days (daylight hours, $s<t$) are applied to $\hat y_t$, so that the interval moves with the season and the weather regime. Because recent errors alone tend to under-cover, the miscoverage level is updated online by adaptive conformal inference~\cite{gibbs2021}: after every daylight hour, $\alpha_{t+1}=\alpha_t+\eta\,(\alpha-e_t)$, where $\alpha=0.2$ is the nominal level, $e_t=1$ if the measured power fell outside the interval and 0 otherwise, and $\eta=0.005$. The next interval uses the $\alpha_{t+1}/2$ and $1-\alpha_{t+1}/2$ quantiles. The long-run coverage then approaches the nominal level even under distribution shift~\cite{gibbs2021}. This guarantee holds on average over time, not for a given hour or weather condition, and Section~\ref{sec:rq2} examines the difference.

\subsection{Forecasting layer}
At issue time $t$, the twin forecasts the power 1, 6 and 24~h ahead from everything measured up to $t$. The forecasters work on the clear-sky index of power, $\kappa_t=y_t/y^{\mathrm{cs}}_t$, where $y^{\mathrm{cs}}_t$ is the physics core under clear-sky irradiance, so that physics handles the daily and seasonal shape and the learners model clouds and system effects. One forecaster per horizon receives the recent clear-sky indices of power and GHI (last value, lags, 3-h mean and variability), the current power and temperature, the clear-sky power and sun position at the target time, calendar terms, the power of the same hour on the previous day, and the smart-persistence forecast $\kappa_t\,y^{\mathrm{cs}}_{t+h}$. The twin uses Extra Trees, the learner selected for the current power (Section~\ref{sec:learned}); LightGBM, CatBoost, an MLP and the stack of all four are reported for comparison, and a physics-informed transformer that reads the last 24~h serves as the deep-learning alternative. Where NWP is available, the forecast GHI and temperature are passed through the physics core, and the resulting NWP-based power and cloud cover are added as features. Only forecast runs issued before $t$ are used: the run of the previous day for 1 and 6~h and the run of two days before for 24~h.

\subsection{Sensor-health layer}
\label{sec:health}
Where online weather is available, the twin uses it as an independent reference for the pyranometer. It learns, on a clean training period, the normal ratio $r_0$ between the on-site and online GHI and the normal variance $v_0$ of their mismatch $d_t=s_t-o_t$, where $s_t$ is the sensor value and $o_t=r_0\,o^{\mathrm{raw}}_t$ the scaled online value (for air temperature, an offset replaces the ratio). In real-time operation the reference must be available for the current hour; the evaluation therefore uses the NWP run of the previous day as a live reference where it exists and reports the archive product NASA POWER, which arrives with a delay of days, separately (Section~\ref{sec:rq3}).

\textit{Recalibration and repair.} The ratio between sensor and online GHI is tracked over a trailing window of $n_r$ days and evaluated at the end of each day. Rescaling starts on the next day only when the ratio has stayed outside the band $r_0(1\pm\delta)$ for five consecutive days and stops when it has stayed within $r_0(1\pm\delta/2)$ for five days. While rescaling is active, the sensor is divided by the ratio, which removes offsets and slow drift but keeps the hour-to-hour information of the sensor. The persistence and the hysteresis prevent rescaling on the natural fluctuation of the ratio. Hours whose reading exceeds the clear-sky GHI by more than 25\% and by more than \SI{200}{W/m^2} (physically implausible as an hourly mean), with a reading frozen over three daylight hours, or with no reading are replaced by $o_t$. The pair $(\delta,n_r)$ is chosen per site on a validation period, the last eight weeks of the training year with faults injected there, from four candidates: rescaling on every excursion with $n_r=14$~days, rescaling with persistence and $n_r\in\{14,28\}$~days (all with $\delta=5$\%), and repair without rescaling.

\textit{Noise-weighted fusion and model switching.} The trailing 7-day variance of $d_t$ is also tracked. Its excess over $v_0$ estimates the noise variance $\hat v_s$ of the sensor, and the model input is the inverse-variance weighted mean
\begin{equation}
\tilde s_t = w_t\,s_t + (1-w_t)\,o_t, \qquad w_t=\frac{v_0}{v_0+\hat v_s}.
\label{eq:fusion}
\end{equation}
Eq.~(\ref{eq:fusion}) attributes the normal mismatch $v_0$ to the online source and any excess to the sensor. Because the mismatch also grows in cloudy weeks, a healthy sensor can be down-weighted for a while, and the results for a healthy sensor include this cost. While $w_t\geq\tau$, the twin uses the clean-trained learner on the fused inputs, and when $w_t<\tau$ it switches to the noise-robust ensemble (Section~\ref{sec:learned}). The threshold $\tau$ was selected per site on the validation period with injected noise, from $\{0.3,0.5,0.7,0.8,0.9,0.95\}$ and a soft blend $w_t\hat y^{\mathrm{clean}}_t+(1-w_t)\hat y^{\mathrm{robust}}_t$ (Supplementary Table~S5).

\subsection{Alerts and degradation}
\label{sec:alerts}
\textit{Deviation alerts.} The twin raises a power alert while the measured energy of the past three days, divided by the energy expected by a frozen copy of the learner (not self-tuned), lies below the 2.5th percentile of this ratio on the validation quarter of the training year. Alerts are suppressed while the sensor is replaced by online weather, so that a sensor fault is not reported as a fault of the system.

\textit{Degradation.} Over the years, the twin tracks a daily performance index, the measured energy of the clear hours of a day divided by the energy that the hybrid model trained on the first year expects from online weather, so that a slowly drifting pyranometer does not add its drift to the apparent degradation. The performance loss rate (PLR) is the median of year-on-year ratios of the index~\cite{jordan2018}, with a 95\% block-bootstrap interval~\cite{kunsch1989}. Because a multi-year record exists at only one site, this layer is demonstrated and validated on injected losses in Supplementary Section~S4.

\section{Data and evaluation}
\label{sec:data}
\subsection{Datasets}
Table~\ref{tab:data} lists the data. DKASC in Alice Springs is a hot desert site; its 5-min data of 2024--2025, aggregated to hourly values, are used for the main experiments, its 2015--2025 history (2023 missing) for the rolling backtest and for degradation, and its 2026 data for a locked confirmatory test. HKUST covers urban rooftops in humid subtropical Hong Kong~\cite{lin2025}, and BR-PVGen utility plants in tropical and subtropical Brazil~\cite{dejesus2026}. The experiments use hourly GHI and air temperature, which every site has. Online weather is the hourly Open-Meteo archive and NASA POWER (CERES satellite irradiance) at each site; BR-PVGen gives plant locations only by state and is not used with online weather. Archived NWP forecasts for DKASC were taken from the Open-Meteo previous-runs archive~\cite{openmeteoprev} (best-match and ECMWF IFS 0.25$^\circ$ models, January 2024 to February 2026); the archive begins after the Hong Kong test period, so strictly causal NWP can be evaluated only at DKASC. No measured PV power from Pakistan is public, and Supplementary Section~S5 only compares the online weather with the nine World Bank ESMAP ground stations there~\cite{esmap}.

\textit{Timestamps.} All hourly values are means over UTC hour boundaries (the convention of the online weather services), stamped at the interval midpoint, and the sun position is computed at that midpoint. Computing the sun position half an hour early or late changes the median hourly nRMSE of the physics core by $-0.2$ to $+0.3$ points in Australia and Hong Kong and by $+1.4$ to $+3.0$ points in Brazil (Supplementary Table~S4), so the convention matters; self-tuning reduces the effect to about 0.3 points.

\textit{Exclusions.} Systems with unknown or mixed orientation, flexible modules, too few usable hours (HKUST: fewer than 2000 in training or test; BR-PVGen: fewer than 3000 in total or 300 daylight hours in training or test) or a weak correlation between hourly power and GHI ($<0.85$) were excluded. The correlation is computed on the training period only, which yields the same 33 and 29 systems as the full record; Supplementary Table~S2 lists every excluded system with its reason. Only three systems were excluded for weak correlation alone, so including them could move the median hourly error of a site by at most 0.07 points, whatever their error. Implausible values, whole-system outages and frozen readings were removed from the training data only.

\begin{table*}[!t]
\caption{Datasets, use and main audit findings.}
\label{tab:data}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{4.7cm}>{\raggedright\arraybackslash}p{5.9cm}}
\toprule
Dataset & Systems, period, use & Main audit findings \\
\midrule
DKASC~\cite{dkasc}, Alice Springs (hot desert) & 5 arrays (mono-Si dual-axis tracker, a-Si, CdTe, 2$\times$poly-Si); train 2024, test 2025; backtest 2015--2025; locked test Jan.--Feb.\ 2026 & Wind channels unusable; GHI spikes up to $6.6\times10^{5}$~W/m$^2$; pyranometer drift of $+0.3$ to $+0.5$\%/year; faulty station irradiance in mid-2016 \\
HKUST~\cite{lin2025}, Hong Kong (humid subtropical, urban) & 33 of 60 rooftops; train May 2021--Apr.\ 2022, test May 2022--Jan.\ 2023 & Invalid metadata file; GHI 20--40\% below online data until Jan.\ 2023 \\
BR-PVGen~\cite{dejesus2026}, Brazil (tropical, subtropical) & 29 of 51 plants (4--41 inverters each); train Mar.--Dec.\ 2024, test Jan.--Jun.\ 2025 & 13\% of weather missing; 15 plants without temperature; locations only by state \\
Open-Meteo previous runs~\cite{openmeteoprev} & Archived NWP at DKASC, 2024--Feb.\ 2026; forecasting and live reference & ECMWF archive starts March 2024 \\
Open-Meteo~\cite{openmeteo}, NASA POWER~\cite{nasapower} & Hourly weather at all sites except BR-PVGen & --- \\
\bottomrule
\end{tabular}
\end{table*}

\subsection{Protocol, baselines and statistics}
\textit{Model selection.} The learner of the twin was selected on a forward-chained validation fold inside the training year: the training hours are split into four contiguous quarters, every candidate is trained on the first three and evaluated on the fourth, and the stack's weights are fitted on the third quarter by learners trained on the first two, so that no weight sees the validation quarter. Self-tuned validation scores use the third quarter as tuning history. The operating settings of the sensor-health layer ($\delta$, $n_r$, persistence, $\tau$) were selected on the last eight weeks of the training year with injected faults and noise. Test results are reported once, for the selected design; Section~\ref{sec:rq1} reports the validation scores on which the choice rests next to the test scores. After this selection the design was frozen and evaluated once more on DKASC data from 2026 that had not been used before (Section~\ref{sec:rq1}).

\textit{Baselines.} The baselines are a PVUSA-type regression $y=G(a+bG+cT_a)$~\cite{astm2848}; black-box LightGBM, XGBoost and random forest~\cite{breiman2001}; an MLP; and four sequence models that see the last 6~h of weather: an LSTM~\cite{hochreiter1997}, a CNN-LSTM, a transformer encoder~\cite{vaswani2017}, and a physics-informed transformer that predicts the residual $y_t-y^{\mathrm{ph}}_t$ (on 25 of the 67 systems because of their training cost: all DKASC arrays and ten systems each from HKUST and BR-PVGen). Where online weather exists, a LightGBM model receives it as extra input features and is trained with noise injection, so that the twin is not the only model with access to the second source. All baselines in the sensor tests are also self-tuned, so that the comparison isolates the sensor-health layer. Forecasts are compared with smart persistence and, at 6 and 24~h, with day-ahead persistence $\hat y_{t+24}=y_t$.

\textit{Tuning budget.} No model, including the learners of the twin, received a hyperparameter search; all were run with fixed settings chosen before the test periods (Supplementary Table~S15). The only data-driven choices were early stopping and learning-rate decay on a 10\% validation split for the neural models. The settings selected on validation ($\delta$, $n_r$, $\tau$) are operating parameters of the sensor-health layer, which the baselines do not have.

\textit{Sensor tests.} The robustness tests use the 38 systems with online weather. Gaussian noise is added to the test-period GHI and air temperature and propagated through the physics core; the SNR is defined from the mean square of daylight GHI and from the daylight variance of temperature. White noise at 10, 5 and 2~dB and first-order autoregressive noise ($\rho=0.9$ per hour) at 2~dB are used; at 2~dB the noise standard deviation is about 80\% of the root-mean-square GHI, i.e.\ a failing sensor. The fault tests give the test-period GHI a $-15$\% or $+10$\% offset, a drift of $+1$\%/month, spikes ($\times3$ on 2\% of hours), frozen readings (10\% of days) or gaps (20\% of hours), and, as more realistic errors, soiling of the sensor that accumulates by 0.3\%/day and is cleaned every 30 days (up to $-9$\%), shading of the sensor before 10:00 (reading reduced to 40\%), a cosine (levelling) error of $+15\%\,(1-\cos\theta_z)$, a logger clock one hour late, and ten burst dropouts of three days each.

\textit{Metrics and statistics.} Accuracy is reported as nRMSE and nMAE in \% of nameplate on daylight test hours, and, because owners and planners act on energy, as the daily and monthly energy error relative to the mean daily or monthly energy; the metric is named with every number. Intervals are assessed by coverage, mean width and the Winkler interval score. Results are medians over systems. Systems at one site share their weather and are therefore not independent, and three sites are too few for a cluster bootstrap over sites; headline differences are given with a 95\% moving-block bootstrap interval over test days (blocks of seven days, 2000 resamples), which resamples the days jointly for all systems of a site and keeps their correlation. Two models are compared with the Diebold--Mariano (DM) test on squared errors~\cite{diebold1995}. Within a site, the loss differential of the two models is averaged over all systems and daylight hours of a test day, which gives one value per day and keeps the correlation between the systems of a site. The statistic uses a Newey--West variance with a lag of seven days and the small-sample correction of Harvey \textit{et al.}~\cite{harvey1997}; the $p$-values of all pairs in one comparison are adjusted with the Benjamini--Hochberg procedure~\cite{benjamini1995}. A negative statistic means that the first model has the lower error. Wilcoxon signed-rank tests over systems with Holm correction are given in Supplementary Table~S14. A non-significant difference is reported as ``no significant difference detected'', not as equivalence.



The operating settings selected on validation are listed per system in Supplementary Table~S1.
'''

# ====================================================================================================
# journal/sec5.tex
# ====================================================================================================
FILES['journal/sec5.tex'] = r'''
\section{Results}
\label{sec:results}
\subsection{RQ1: accuracy from commissioning to one year}
\label{sec:rq1}
\textit{Cold start.} Without any training data, the physics core with the first-week scale $\lambda$ and hourly self-tuning predicted the monthly energy with a median error of 0.46, 1.14 and 0.78\% in Australia, Hong Kong and Brazil, at an hourly nRMSE of 3.2, 6.0 and 8.3\% (Table~\ref{tab:main}, first block). Without self-tuning the same model had monthly errors of 4.8, 12.2 and 10.5\%. At a new site, it is the measured power, not a learned model, that removes most of the systematic error. The result does not depend much on when the twin starts or on errors in the metadata (Supplementary Table~S4). Started in any of the twelve months, the self-tuned core had a median monthly error of 0.46--0.51\% in Australia and 1.17--1.34\% in Hong Kong. A tilt or azimuth error of $\pm10^\circ$, or a 10\% error of the scale, changed the monthly error by at most 0.23 points (median of the paired differences) and the hourly nRMSE by $-0.4$ to $+1.3$ points. Without self-tuning, a $+10^\circ$ tilt error raised the median monthly error of the four fixed Australian arrays from 4.0 to 11.6\%. With eight weeks of data, fine-tuning the transferred hybrid model gave an hourly nRMSE of 7.8\% in Hong Kong and 9.0\% in Brazil, lower than a model trained only on the same eight weeks on 27 of 33 and 27 of 29 systems (Fig.~\ref{fig:accuracy}, Supplementary Table~S3).

\textit{One year of local data.} Table~\ref{tab:main} names the configuration behind every number. Trained on one year, the physics-residual Extra Trees predicted the hourly power with a median nMAE of 1.01, 3.55 and 6.20\% of nameplate. With hourly self-tuning, which is the twin without the sensor-health layer, the nMAE fell to 0.86, 3.20 and 4.68\% (nRMSE 1.31, 5.07 and 6.89\%), the daily energy error was 1.2, 5.5 and 3.2\% and the monthly energy error 0.15, 0.88 and 0.49\%. Self-tuning lowered the hourly nRMSE on 66 of 67 systems and the monthly error on all 67, and the 95\% day-block bootstrap interval of the median hourly gain lies above zero at every site (0.07--0.19, 0.07--0.29 and 1.33--2.64 points). Compared with the self-tuned physics core, which needs no training, the learned correction cuts the hourly nRMSE by more than half in Australia (3.2 to 1.3\%) and by 0.9--1.4 points elsewhere, and it lowers the monthly error at all three sites. This is the benefit of a year of local data. On the 38 systems with online weather, passing a healthy sensor through the sensor-health layer cost 0.2 points of hourly nRMSE in Hong Kong and 1.3 points in Australia with the live reference (0.5 with NASA POWER), and it raised the monthly energy error (last block of Table~\ref{tab:main}). Section~\ref{sec:rq3} shows what the layer gains when the sensor is not healthy. The error that remains in Hong Kong and Brazil reflects the input data. In Hong Kong the pyranometers read 20--40\% below the online data for most of the test period and many rooftops are shaded by neighbouring buildings; in Brazil the plants are located only by state, so the physics core cannot know their exact sun geometry. The self-tuning factor is limited to 0.7--1.3 so that it cannot absorb gross faults. It reached a limit on more than 1\% of the daylight test hours at 10 of the 67 systems, all of which had lost or gained output beyond the band; a wider band of 0.5--2.0 left the median error unchanged, so persistent operation at a limit is better reported as an alert.

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_accuracy.pdf}
\caption{(a) Hourly nRMSE versus the amount of local data (median over systems; shading: interquartile range of the transferred and fine-tuned model). (b) Daily energy error of the local model with on-site sensors, Open-Meteo and NASA POWER (bars: median; whiskers: interquartile range).}
\label{fig:accuracy}
\end{figure*}

TABMAIN

\textit{Model choice on a validation fold.} Table~\ref{tab:models} gives, for every candidate learner, the error on the validation quarter of the training year, on which the learner was chosen, next to the test error. TEXTMODELS

TABMODELS

\textit{Comparison with baselines.} Fig.~\ref{fig:dmnow} compares the twin with eight other models in pairwise Diebold--Mariano tests on the squared hourly error. Every baseline received the same hourly self-tuning as the twin, so the tests compare the learners and not the correction; ``Twin, static'' is the same Extra Trees without self-tuning. In Australia the twin was significantly more accurate than every other model (DM statistic $-3.8$ to $-24.5$). In Hong Kong it was significantly better than seven of the eight; the self-tuned black-box random forest had a similar error (DM $=0.4$, adjusted $p=0.71$). In Brazil the self-tuned black-box LightGBM and random forest were not significantly different from the twin, which remained significantly better than the other six models. Self-tuning mattered more than the learner: in Hong Kong and Brazil the static twin was significantly worse than every self-tuned model, including the self-tuned physics core that uses no training data at all.

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_dm_nowcast.pdf}
\caption{Pairwise Diebold--Mariano statistics for the squared hourly error of the current power on the test periods (row model against column model; negative: the row model is more accurate). Loss differentials are averaged over the systems of a site and the daylight hours of each day; Newey--West variance with a 7-day lag. *Benjamini--Hochberg-adjusted $p<0.05$. All models except ``Twin, static'' are self-tuned; the baselines are described in Section~\ref{sec:data}.}
\label{fig:dmnow}
\end{figure*}

\textit{Stability across years and a locked test.} TEXTBACKTEST

TABBACKTEST



\textit{Deep learning.} On the subset of 25 systems, the four sequence models reached a median nRMSE of 6.9--7.3\% on clean data, against 7.0\% for the static Extra Trees, and no difference was significant after Holm correction (Supplementary Table~S14). The tree learner was more accurate in Australia (1.5 against 2.0--2.5\%), while the physics-informed transformer was slightly better in Brazil. The result does not show that Extra Trees is a better learner than a sequence model. It was chosen because it was the most accurate candidate on validation, and it trains in a few seconds per system on two CPU cores, which makes retraining cheap. Self-tuning does not depend on the learner and would apply to a sequence model as well.

\subsection{RQ2: calibration of the prediction intervals}
\label{sec:rq2}
TEXTINTERVALS

TABINTERVALS

\subsection{RQ3: the sensor-health layer under noise and faults}
\label{sec:rq3}
TEXTROBUST

TABROBUST

\textit{A real sensor fault.} TEXTREALFAULT

\textit{Alerts and sensor states.} TEXTALERTS

\subsection{RQ4: forecasting and use without an on-site sensor}
\label{sec:rq4}
\textit{Forecasts 1--24~h ahead.} Table~\ref{tab:forecast} gives the forecast errors. From measurements alone, Extra Trees had a lower nRMSE than the best persistence forecast on all 5 Australian arrays, 32 of 33 Hong Kong rooftops and all 29 Brazilian plants at every horizon, with median skills of 9--22\%, and the stacked ensemble was within 0.2 points of it. On nMAE, however, day-ahead persistence remained competitive at 24~h without weather forecasts (6.3 against 7.2\% in Australia and 10.7 against 11.1\% in Hong Kong), because a forecaster trained on squared error hedges towards the mean on uncertain days. NWP removes this limitation. With the archived forecasts at DKASC, Extra Trees reached an nRMSE of 5.5, 8.0 and 8.7\% and an nMAE of 2.7, 4.1 and 4.5\% at 1, 6 and 24~h, with skills of 18, 37 and 32\% over persistence on all five arrays. Passed through the physics core alone, the NWP forecast reached 9.2--9.6\% nRMSE, so the learners, which also see the recent measurements, add about one point at 6 and 24~h and much more at 1~h.

Fig.~\ref{fig:dmfc} tests these differences. At 1~h, Extra Trees was significantly more accurate than all seven other forecasters. At 6~h it was significantly better than five of them, and LightGBM and CatBoost were not significantly different. At 24~h it was significantly better than six, and the physics-informed transformer was not significantly different (DM $=0.5$, adjusted $p=0.61$). Every learner was significantly better than both persistence and the NWP passed through the physics core at 6 and 24~h. Self-tuning did not improve the forecasts (nRMSE of Extra Trees with NWP from 5.47 to 5.52\% at 1~h and from 8.67 to 8.95\% at 24~h), because a seven-day correction lags the weather-driven errors that dominate a forecast; the twin applies it only to the current power. The experiment covers one site and uses the previous-day run for 1 and 6~h, so the 1--6~h skill is a lower bound for an operational system with intraday runs.

Fig.~\ref{fig:week} overlays the 1-h-ahead forecasts of all eight models on the measured power for one test week at array A4, chosen automatically as the complete week with the most variable daily energy. In this week the twin, the stacked ensemble and LightGBM had the same nRMSE (6.7\%), CatBoost and the MLP 7.0\%, smart persistence 7.2\%, and the physics-informed transformer and the NWP passed through the physics core the largest errors (9.5 and 8.8\%). All forecasts overestimated the power on the first overcast day and lagged the cloud that halved the output on the afternoon of 29 May; on the clear days that followed, the learners were close to the measurement. The twin's 80\% interval, built from its recent relative errors with the adaptive conformal update and using only targets already observed at the issue time, covered 80\% of the daylight hours of the test year at this array, with a mean width of 15.9\% of nameplate. Because Fig.~\ref{fig:week} spans a week, Fig.~\ref{fig:day} shows a single day at hourly resolution. On this day the twin followed the measured midday peak, while the other models stayed several points below it (daily nRMSE 1.5\% against 2.9--5.8\%). The day was picked to show the twin at its best. A fairer summary is that, over the test year, the twin had the lowest daily nRMSE of the eight models on 58\% of the days at this array and on 51\% of all array-days, and that the Diebold--Mariano tests above confirm its advantage at 1~h.

\begin{table*}[!t]
\caption{Hourly forecast error by horizon, median over systems: nRMSE / nMAE (\% of nameplate). Persistence: smart persistence at 1~h, day-ahead persistence at 6 and 24~h. NWP: archived previous-day (1, 6~h) and two-day-old (24~h) runs at DKASC only. Bold: lowest nRMSE per column.}
\label{tab:forecast}
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
 & \multicolumn{3}{c}{Australia (5)} & \multicolumn{3}{c}{Hong Kong (33)} & \multicolumn{3}{c}{Brazil (29)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Model & 1 h & 6 h & 24 h & 1 h & 6 h & 24 h & 1 h & 6 h & 24 h \\
\midrule
\multicolumn{10}{l}{\textit{Measurements only}}\\
Persistence & 6.5 / 3.9 & 12.8 / 6.4 & 12.8 / 6.3 & 9.3 / 6.1 & 16.7 / 10.6 & 16.7 / 10.7 & 14.3 / 10.3 & 22.3 / 15.4 & 22.2 / 15.4 \\
LightGBM & 6.0 / 3.3 & 10.3 / 6.5 & 12.4 / 8.1 & 8.7 / 5.8 & 16.1 / 12.0 & 17.9 / 13.3 & 13.7 / 10.2 & 20.2 / 15.6 & 20.9 / 16.2 \\
CatBoost & 5.9 / 3.2 & 10.3 / 6.5 & 12.4 / 8.0 & 8.5 / 5.7 & 15.9 / 12.1 & 17.8 / 13.5 & 13.4 / 10.0 & 20.2 / 16.1 & 21.5 / 17.0 \\
Extra Trees (twin) & \textbf{5.7} / 3.0 & 10.0 / 6.1 & 11.1 / 7.2 & \textbf{8.0} / 5.2 & \textbf{14.5} / 10.4 & \textbf{15.4} / 11.1 & \textbf{12.9} / 9.4 & \textbf{18.8} / 14.2 & 18.6 / 14.6 \\
MLP & 6.3 / 3.6 & 9.9 / 6.2 & \textbf{10.7} / 6.6 & 9.2 / 6.4 & 15.6 / 11.3 & 16.4 / 12.2 & 22.2 / 17.5 & 25.9 / 20.4 & 27.2 / 21.4 \\
Stacked ensemble & \textbf{5.7} / 2.9 & \textbf{9.8} / 5.9 & 11.1 / 7.2 & \textbf{8.0} / 5.2 & 14.6 / 10.6 & \textbf{15.4} / 11.1 & \textbf{12.9} / 9.4 & \textbf{18.8} / 14.2 & \textbf{18.4} / 14.4 \\
\midrule
\multicolumn{10}{l}{\textit{With NWP forecasts (Australia)}}\\
NWP + physics core & 9.2 / 6.3 & 9.2 / 6.3 & 9.6 / 6.8 & & & & & & \\
Extra Trees (twin) & \textbf{5.5} / 2.7 & \textbf{8.0} / 4.1 & \textbf{8.7} / 4.5 & & & & & & \\
Stacked ensemble & 5.8 / 3.0 & 8.3 / 4.5 & 9.0 / 4.8 & & & & & & \\
Transformer, physics-informed & 7.0 / 3.8 & 8.3 / 4.4 & \textbf{8.7} / 4.6 & & & & & & \\
\bottomrule
\end{tabular}}
\end{table*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_dm_forecast.pdf}
\caption{Pairwise Diebold--Mariano statistics for the squared hourly forecast error at DKASC with archived NWP (five arrays, test year 2025; row model against column model, negative: the row model is more accurate). *Benjamini--Hochberg-adjusted $p<0.05$. Persistence: smart persistence at 1~h, day-ahead persistence at 6 and 24~h. PI: physics-informed.}
\label{fig:dmfc}
\end{figure*}

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_week.pdf}
\caption{1-h-ahead forecasts with NWP of all eight models at DKASC array A4 for the test week with the most variable daily energy (26 May to 1 June 2025), with the measured power (black) and the 80\% interval of the twin. Numbers in brackets: nRMSE over this week. Night hours are drawn as zero.}
\label{fig:week}

\vspace{8pt}
\includegraphics[width=0.66\linewidth]{figures/fig_day.pdf}
\caption{1-h-ahead forecasts with NWP of all eight models over one day at hourly steps (DKASC array A4, 10 December 2025), with the measured power (black). The day was selected as one on which the twin's margin over the other models was among the largest, so it shows the twin at its best, not a typical day. Numbers in brackets: nRMSE over the daylight hours of this day.}
\label{fig:day}
\end{figure*}



\textit{Comparison with published results.} Results on DKASC are rarely directly comparable, because studies use different arrays, resolutions, horizons, test periods and normalizations. Song \textit{et al.}~\cite{song2025} report a normalized MAE of about 5\% and a normalized RMSE of about 10\% for 5-min-ahead probabilistic forecasts on three DKASC arrays; the twin's 1-h-ahead forecast with NWP has an nMAE of 2.7\% and an nRMSE of 5.5\% on a year of hourly data from five arrays, and hourly averaging removes the minute-scale variability that dominates 5-min forecasts. For day-ahead forecasts of the site total of 13 DKASC plants, a preprint~\cite{jiang2023} reports a normalized MAE of 2.64\%, normalized by the maximum power over all hours including the night; the twin's 4.5\% nMAE at 24~h refers to daylight hours of single arrays. These numbers indicate that the twin is competitive on this benchmark, not that it is better.

\textit{Without an on-site sensor.} Table~\ref{tab:sensorfree} gives the twin driven only by online weather on the 38 systems where it exists, evaluated on measured power. Static, the local hybrid driven by NASA POWER predicts the monthly energy within 2.3\% in Australia and 7.7\% in Hong Kong; with self-tuning, which needs nothing but the inverter power, within 0.7 and 1.8\%, and the physics core with the first-week scale and self-tuning, which needs no training at all, within 0.9 and 2.1\%. The hourly error stays at the level of the online irradiance (nRMSE 6.2 and 11.2\%), because self-tuning removes biases, not the hour-to-hour error of the weather input.

No measured PV power from Pakistan is public, so the twin could not be tested there; Supplementary Section~S5 compares the online irradiance with the nine national ground stations: its daily error there (5.2--20.9\%) stays below the 28.7--32.7\% at the Hong Kong site, where the sensor-free twin was evaluated on measured power.

TABSENSORFREE
'''

# ====================================================================================================
# journal/sec67.tex
# ====================================================================================================
FILES['journal/sec67.tex'] = r'''
\section{Discussion}
\label{sec:discussion}
\textit{What makes the twin accurate.} The measured power is the most valuable input. Hourly self-tuning from it removes slow biases that no static model can know. It brought the monthly energy error to about 1\% or less at all sites with a year of data, kept the untrained physics core within 0.5--1.1\% per month, and absorbed orientation errors and constant calibration errors of the pyranometer. The Diebold--Mariano tests point the same way: once every model was self-tuned, several learners were statistically indistinguishable in Hong Kong and Brazil, whereas the static twin was worse than all self-tuned models there. The physics core supplies the daily and seasonal shape and makes the twin usable from commissioning, and the learned correction adds what physics cannot know, such as shading and clipping at a particular site. Beyond a few hours ahead, the skill comes from the weather forecast.

\textit{What the sensor-health layer adds, and what it does not.} Because the baselines were self-tuned as well, the experiments separate two kinds of sensor error. Errors that change slowly and multiplicatively, such as an offset, drift, soiling of the dome or a levelling error, are absorbed by self-tuning alone; for them the layer brings no gain and costs some accuracy. Errors that change from hour to hour, such as noise, spikes, frozen readings, gaps and dropouts, are not absorbed by self-tuning, and neither was the real station failure of 2016. For these the layer is what keeps the prediction usable. TEXTDISCLAYER Some errors defeat both: a logger clock that is one hour late shifts every reading in time, and a sensor shaded in the morning differs from the array in a way that neither the online reference nor a scale factor can correct; these need a timestamp check and a horizon survey at commissioning.

\textit{Deployment.} Fusion and switching need the online value of the current hour, which forecast services provide; the live NWP reference used here is the previous-day run, and a nowcast or a same-day run would be a better reference. Archive products such as NASA POWER arrive days later and suit recalibration and degradation analysis. A frozen copy of the model should be kept for alerts, because the self-tuned model detected slow losses later (Section~\ref{sec:rq3}). A prediction, including the physics core, takes about 40~ms on one x86 core, and the Extra Trees learner trains in a few seconds per system on two cores; whether this suffices for low-power edge devices was not tested.

\textit{Limitations.} Most limitations come from the data that are publicly available. Only three sites publish PV power together with on-site weather. BR-PVGen gives plant locations only by state, so its systems could not be paired with online weather, and the online-weather and sensor experiments therefore cover the 38 systems of two sites. The NWP archive begins in 2024, after the Hong Kong test period, so causal forecasts with NWP could be evaluated at one site only, and with previous-day runs rather than intraday runs. The Hong Kong pyranometers read 20--40\% below the online data for most of the test period; the first-week scale and self-tuning absorb this, but it means that the ``healthy'' Hong Kong sensor is itself biased. Systems at one site share their weather, so the effective sample is closer to three climates than to 67 independent systems; the day-level Diebold--Mariano tests and the day-block bootstrap account for this within a site, not across sites. No measured PV power from Pakistan, or from any other region without public monitoring data, was available, so the twin has not been validated on such rooftops; Supplementary Section~S5 checks only its weather input there. Degradation was demonstrated at a single site (Supplementary Section~S4). All learners were run with fixed settings and one seed, and foundation models for time series were not evaluated.

\section{Conclusion}
\label{sec:conclusion}
This paper presented a self-tuning, physics-informed digital twin for PV power prediction and evaluated it on 67 systems in three climates.

RQ1: Without training data, the physics core with a first-week scale and hourly self-tuning predicted the monthly energy within a median 0.5--1.1\%. With one year of data, the self-tuned physics-residual Extra Trees, chosen on a validation fold, predicted the hourly power with a median nMAE of 0.9, 3.2 and 4.7\% of nameplate and the monthly energy within 0.2--0.9\%. In Diebold--Mariano tests it was more accurate than all eight baselines in Australia and than six or seven of them in Hong Kong and Brazil. Its hourly nRMSE stayed at 1.4--2.4\% in seven backtest years at the Australian site and was 1.1\% on a locked test with 2026 data.

RQ2: With adaptive conformal inference, the 80\% intervals covered 79--80\% of hours on every system. This calibration holds on average only: overcast and early-morning hours were under-covered, and an input-dependent conformalized quantile regression with the same update corrects most of this.

RQ3: Self-tuning alone absorbed slow, multiplicative pyranometer errors. Errors that change from hour to hour needed the sensor-health layer, which about halved the hourly nRMSE under heavy noise and cut the error of a real station failure from 9.2 to 2.9\%. With a healthy sensor the layer cost 0.2--1.3 points, depending on the quality of the online reference.

RQ4: With strictly causal NWP at one site, the forecasts 1, 6 and 24~h ahead had an nMAE of 2.7, 4.1 and 4.5\%, and in Diebold--Mariano tests the twin's Extra Trees was more accurate than all seven other forecasters at 1~h and than five or six of them at 6 and 24~h. Without any on-site sensor, the self-tuned twin predicted the monthly energy within 0.7--1.8\% with NASA POWER.

Future work will use intraday NWP runs as the live reference, make the recalibration rule more specific, validate the twin on monitored rooftops in regions without public data, and couple its day-ahead forecasts with load and battery scheduling.
'''

# ====================================================================================================
# journal/tab_alerts.tex
# ====================================================================================================
FILES['journal/tab_alerts.tex'] = r'''
\begin{table}[!t]
\caption{Power alerts on injected losses (all 67 systems, six onsets each): detection rate within 30 days and median delay (days) of the alert rule applied to the frozen model and, for comparison, to the self-tuned model; false alarms per month on the unfaulted test periods (median over systems).}
\label{tab:alerts}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Frozen model} & \multicolumn{2}{c}{Self-tuned model} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Injected loss & detected & delay (d) & detected & delay (d) \\
\midrule
Step $-10$\% & 88\% & 1.0 & 84\% & 1.0 \\
Step $-20$\% & 94\% & 0.0 & 91\% & 0.0 \\
Step $-30$\% & 95\% & 0.0 & 94\% & 0.0 \\
Step $-50$\% & 98\% & 0.0 & 95\% & 0.0 \\
Ramp $-10$\% & 84\% & 2.0 & 80\% & 5.0 \\
Ramp $-20$\% & 90\% & 2.0 & 83\% & 5.0 \\
Ramp $-30$\% & 94\% & 2.0 & 86\% & 4.0 \\
Ramp $-50$\% & 96\% & 2.0 & 93\% & 4.0 \\
\midrule
False alarms per month & \multicolumn{2}{c}{1.34} & \multicolumn{2}{c}{1.03} \\
\bottomrule
\end{tabular}
\end{table}'''

# ====================================================================================================
# journal/tab_backtest.tex
# ====================================================================================================
FILES['journal/tab_backtest.tex'] = r'''
\begin{table*}[!t]
\caption{Rolling-origin backtest at DKASC and locked confirmatory test (RQ1, RQ3): train on year $Y$, test on year $Y+1$; four fixed arrays (2023 missing); last row: design frozen before the 2026 data were used, all five arrays, test 1 January--11 February 2026. Median over arrays of the hourly nRMSE (\% of nameplate) and the monthly energy nMAE (\% of the mean monthly energy; 2026: January only). One pipeline and one self-tuning rule for all columns. Reference of the sensor-health layer: archive weather until 2022, live NWP from 2024.}
\label{tab:backtest}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccccc}
\toprule
 & & \multicolumn{4}{c}{Hourly nRMSE} & \multicolumn{4}{c}{Monthly nMAE} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Train/test & Arrays & \makecell{physics\\+ scale} & static & \makecell{self-\\tuned} & \makecell{full\\twin} & \makecell{physics\\+ scale} & static & \makecell{self-\\tuned} & \makecell{full\\twin} \\
\midrule
2015/2016 (station fault) & 3 & 9.42 & 9.17 & 9.16 & 2.93 & 5.19 & 4.39 & 3.64 & 0.51 \\
2016/2017 & 4 & 3.30 & 2.07 & 1.58 & 1.59 & 4.13 & 2.18 & 0.55 & 0.56 \\
2017/2018 & 4 & 5.25 & 2.79 & 2.24 & 2.60 & 6.79 & 2.47 & 0.52 & 0.38 \\
2018/2019 & 4 & 4.88 & 1.75 & 1.43 & 1.47 & 7.01 & 1.53 & 0.31 & 0.40 \\
2019/2020 & 4 & 4.19 & 1.63 & 1.44 & 2.26 & 5.09 & 1.41 & 0.35 & 0.92 \\
2020/2021 & 4 & 5.17 & 3.02 & 2.31 & 2.35 & 5.74 & 2.09 & 0.79 & 0.79 \\
2021/2022 & 4 & 4.85 & 2.49 & 2.42 & 2.45 & 7.35 & 1.42 & 0.94 & 0.94 \\
2024/2025 & 4 & 4.46 & 1.82 & 1.56 & 2.76 & 4.08 & 1.48 & 0.30 & 1.16 \\
\midrule
2025/2026 (locked) & 5 & 2.55 & 1.21 & 1.13 & 2.71 & 1.29 & 1.21 & 0.42 & 0.49 \\
\midrule
Mean of 31 array-years & & 5.36 & 3.05 & 2.76 & 2.46 & 6.46 & 2.37 & 0.96 & 0.84 \\
Mean without the fault year & & 4.91 & 2.40 & 2.08 & 2.41 & 6.56 & 2.14 & 0.68 & 0.87 \\
\bottomrule
\end{tabular}
\end{table*}'''

# ====================================================================================================
# journal/tab_hyper_supp.tex
# ====================================================================================================
FILES['journal/tab_hyper_supp.tex'] = r'''
\begin{table}[!htbp]
\caption{Settings of the twin and the baselines. Hyperparameters were fixed before any evaluation; the learner, $\delta$, $n_r$, persistence and $\tau$ were selected on validation data inside the training year.}
\label{tab:shyper}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}p{10.0cm}}
\toprule
Component & Settings \\
\midrule
Physics core & Erbs decomposition, Hay--Davies transposition, Sandia cell temperature; $L=0.14$; wind \SI{1}{m/s} if missing \\
First-week scale $\lambda$ & median of $y_t/y^{\mathrm{ph}}_t$ over hours with $k_t>0.5$, $\theta_z<70^\circ$ and $y^{\mathrm{ph}}_t>0.1$ \\
Learned correction & selected: physics-residual Extra Trees (300 trees, min.\ 3 samples per leaf, 70\% of features per split); candidates: physics-residual LightGBM (600 trees, learning rate 0.04), CatBoost (800 iterations, depth 6), XGBoost (600 trees, depth 6); physics-only hybrid and black box (LightGBM, 400 trees, learning rate 0.05, 31 leaves); MLP (128--64); mean and stacked ensemble (non-negative least-squares weights fitted on held-out predictions); noise-robust ensemble: LightGBM and MLP with online features and noise injection \\
Self-tuning & energy ratio over the past 7~d (prediction $>10$\% of nameplate), limited to 0.7--1.3 \\
Prediction intervals & quantiles of relative residuals over the trailing 14~d; adaptive conformal update of the level, $\eta=0.005$ \\
Baselines & XGBoost (400 trees, depth 6); random forest (150 trees); MLP (64--32, early stopping); sequence models: 6-h window, 64 units, AdamW, early stopping, learning-rate decay \\
Noise injection & one noisy copy of every training row, SNR uniform in 2--20~dB \\
Sensor-health layer & reference: live NWP (previous-day run) or NASA POWER; $\delta=5$\%; rescaling on every excursion ($n_r=14$~d) or with persistence (5~d out of band to start, 5~d within $\delta/2$ to stop; $n_r\in\{14,28\}$~d), or repair only; fusion window 7~d; spike: $>1.25\times$ and $>\SI{200}{W/m^2}$ above clear sky; frozen: zero variance over 3~h; $\tau$ selected on validation \\
Forecasting & per horizon: Extra Trees (twin); LightGBM, CatBoost, MLP and their stack for comparison; transformer: 24-h window, 2 layers, 64 units; NWP: previous runs, day $-1$ (1, 6~h) and day $-2$ (24~h) \\
\bottomrule
\end{tabular}
\end{table}'''

# ====================================================================================================
# journal/tab_intervals.tex
# ====================================================================================================
FILES['journal/tab_intervals.tex'] = r'''
\begin{table*}[!t]
\caption{Calibration and sharpness of the prediction intervals (RQ2): median over systems on the test periods. Upper block: coverage (PICP) and mean width (\% of nameplate) of the twin's intervals from recent errors, without and with adaptive conformal inference (ACI). Lower block, 80\% level: PICP, Winkler score and mean pinball loss (\% of nameplate; lower is better) of the twin and of quantile-regression baselines (LightGBM with quantile loss; split conformalized quantile regression, CQR; CQR with the same ACI update). CRPS of the twin's predictive distribution (19 quantiles of recent relative errors): 0.72, 2.79, 3.72\% of nameplate in Australia, Hong Kong and Brazil.}
\label{tab:intervals}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccc}
\toprule
Nominal & Method & Australia (5) & Hong Kong (33) & Brazil (29) \\
\midrule
50\% & recent errors & 0.46 (1.4) & 0.45 (6.0) & 0.47 (7.2) \\
50\% & ACI & 0.50 (1.6) & 0.50 (6.8) & 0.49 (7.7) \\
70\% & recent errors & 0.65 (2.4) & 0.63 (10.0) & 0.67 (12.2) \\
70\% & ACI & 0.70 (2.9) & 0.70 (11.9) & 0.69 (13.0) \\
80\% & recent errors & 0.75 (3.4) & 0.73 (13.0) & 0.77 (15.8) \\
80\% & ACI & 0.80 (4.5) & 0.80 (16.3) & 0.79 (16.8) \\
90\% & recent errors & 0.85 (6.2) & 0.83 (18.0) & 0.87 (22.6) \\
90\% & ACI & 0.90 (8.1) & 0.90 (25.9) & 0.89 (24.4) \\
\midrule
\multicolumn{5}{l}{\textit{80\% level: PICP / Winkler score / pinball loss}}\\
80\% & Twin, ACI & 0.80 / 6.2 / 0.31 & 0.80 / 20.6 / 1.03 & 0.79 / 24.1 / 1.21 \\
80\% & Twin, recent errors & 0.75 / 5.6 / 0.28 & 0.73 / 19.1 / 0.96 & 0.77 / 23.9 / 1.19 \\
80\% & Quantile LightGBM & 0.54 / 6.7 / 0.34 & 0.56 / 20.5 / 1.03 & 0.44 / 38.8 / 1.94 \\
80\% & CQR (split) & 0.82 / 6.1 / 0.31 & 0.77 / 18.4 / 0.92 & 0.71 / 33.5 / 1.67 \\
80\% & CQR + ACI & 0.80 / 6.1 / 0.31 & 0.79 / 17.7 / 0.89 & 0.80 / 29.9 / 1.50 \\
\bottomrule
\end{tabular}
\end{table*}'''

# ====================================================================================================
# journal/tab_main.tex
# ====================================================================================================
FILES['journal/tab_main.tex'] = r'''
\begin{table*}[!t]
\caption{Accuracy of the twin by configuration (RQ1): median over systems on the test periods. Hourly errors in \% of nameplate (daylight hours); daily and monthly errors in \% of the mean daily or monthly energy. Self-tuning: global 7-day factor. The last block is the full twin with the sensor-health layer on the systems with online weather (Australia: live NWP reference; Hong Kong: NASA POWER), with a healthy sensor. $^\dagger$38 systems with online weather.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccc}
\toprule
Configuration & Metric & Australia (5) & Hong Kong (33) & Brazil (29) \\
\midrule
Physics + scale, no training & hourly nRMSE & 4.1 & 7.6 & 11.6 \\
 & monthly nMAE & 4.79 & 12.15 & 10.47 \\
Physics + scale, self-tuned, no training & hourly nRMSE & 3.2 & 6.0 & 8.3 \\
 & monthly nMAE & 0.46 & 1.14 & 0.78 \\
\midrule
Extra Trees, static (1 year) & hourly nRMSE & 1.54 & 5.44 & 8.93 \\
 & hourly nMAE & 1.01 & 3.55 & 6.20 \\
 & daily nMAE & 1.53 & 6.85 & 9.39 \\
 & monthly nMAE & 1.03 & 4.53 & 8.88 \\
Twin without sensor layer (Extra Trees, self-tuned) & hourly nRMSE & 1.31 & 5.07 & 6.89 \\
 & hourly nMAE & 0.86 & 3.20 & 4.68 \\
 & daily nMAE & 1.17 & 5.45 & 3.21 \\
 & monthly nMAE & 0.15 & 0.88 & 0.49 \\
 & 80\% interval coverage & 0.80 & 0.80 & 0.79 \\
 & 80\% interval width & 4.5 & 16.3 & 16.8 \\
\midrule
Twin without sensor layer, 38 systems$^\dagger$ & hourly nRMSE & 1.32 & 5.07 & -- \\
 & monthly nMAE & 0.31 & 1.29 & -- \\
Full twin with sensor-health layer, 38 systems$^\dagger$ & hourly nRMSE & 2.65 & 5.24 & -- \\
 & monthly nMAE & 1.15 & 1.78 & -- \\
\bottomrule
\end{tabular}
\end{table*}'''

# ====================================================================================================
# journal/tab_models.tex
# ====================================================================================================
FILES['journal/tab_models.tex'] = r'''
\begin{table*}[!t]
\caption{Model choice (RQ1): median hourly nRMSE (\%) of every candidate on the validation fold (last quarter of the training year, learners trained on the first three quarters; stack weights fitted on the third quarter), on which the learner was chosen, and on the test period, both self-tuned (static values in Supplementary Table~S8). Bold: lowest validation error per site.}
\label{tab:models}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Learner & validation & test & validation & test & validation & test \\
\midrule
Hybrid (physics features) & 1.89 & 1.65 & 6.11 & 6.05 & 6.90 & 7.45 \\
Hybrid + time, LightGBM & 1.36 & 1.41 & 5.42 & 5.39 & 6.34 & 7.20 \\
Hybrid + time, CatBoost & 1.32 & 1.31 & 5.67 & 5.19 & 6.49 & 7.05 \\
Hybrid + time, XGBoost & 1.36 & 1.35 & 5.79 & 5.39 & 6.43 & 6.98 \\
Hybrid + time, Extra Trees (twin) & \textbf{1.31} & 1.31 & \textbf{4.78} & 5.07 & \textbf{5.93} & 6.89 \\
Black box, LightGBM & 2.61 & 1.72 & 5.19 & 5.39 & 6.42 & 7.44 \\
MLP (physics + time) & 4.27 & 1.66 & 6.12 & 5.14 & 6.19 & 7.23 \\
Mean of the seven & 1.37 & 1.33 & 5.02 & 5.17 & 5.95 & 6.64 \\
Stacked ensemble & 1.37 & 1.30 & 4.96 & 5.01 & 6.14 & 6.55 \\
\bottomrule
\end{tabular}
\end{table*}'''

# ====================================================================================================
# journal/tab_robust.tex
# ====================================================================================================
FILES['journal/tab_robust.tex'] = r'''
\begin{table*}[!t]
\caption{Ablation of the twin under sensor faults and noise on the 38 systems with online weather: median hourly nRMSE (\% of nameplate) on the test period; last column: monthly energy nMAE (\%) with a healthy sensor. Every configuration except the first two rows is self-tuned; the clean-trained learner is the twin's Extra Trees. Australia: live reference (previous-day NWP run); Hong Kong: NASA POWER. Recalibration rule selected on validation (Supplementary Table~S6). NI: noise injection. $^*$Raw-sensor models cover only the hours with a reading; the twin covers all hours. Bold: lowest per column and site.}
\label{tab:robust}
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccccccccccccc}
\toprule
 & \multicolumn{6}{c}{Slow, multiplicative errors} & \multicolumn{4}{c}{Hour-to-hour errors} & \multicolumn{2}{c}{Other} & \multicolumn{4}{c}{Noise (SNR)} & Monthly \\
\cmidrule(lr){2-7}\cmidrule(lr){8-11}\cmidrule(lr){12-13}\cmidrule(lr){14-17}\cmidrule(lr){18-18}
Configuration & Clean & $-15$\% & $+10$\% & Drift & Soiling & Cosine & Spikes & Frozen & Gaps$^*$ & Drop-outs$^*$ & Shading & Clock & 10 dB & 5 dB & 2 dB & 2 dB AR & clean \\
\midrule
\multicolumn{18}{l}{\textit{Australia (5), live NWP reference}}\\
Physics + scale (no training, static) & 4.1 & 7.4 & 8.0 & 6.6 & 3.9 & 6.0 & 5.9 & 6.6 & 4.1 & 4.0 & 8.9 & 14.0 & 14.8 & 21.9 & 26.8 & 27.2 & 4.79 \\
Extra Trees, raw sensor (static) & 1.5 & 7.3 & 5.0 & 3.9 & 2.2 & 2.8 & 4.2 & 4.7 & 1.5 & 1.5 & 8.3 & 14.0 & 13.7 & 20.5 & 25.0 & 25.9 & 1.03 \\
Extra Trees, raw sensor & \textbf{1.3} & 2.3 & \textbf{1.6} & \textbf{1.5} & \textbf{2.1} & \textbf{1.7} & 4.0 & 4.6 & \textbf{1.3} & \textbf{1.3} & 8.5 & 13.8 & 13.7 & 20.4 & 24.6 & 24.2 & 0.31 \\
\quad + repair & \textbf{1.4} & 2.3 & 2.6 & 2.0 & \textbf{2.1} & \textbf{1.8} & \textbf{2.0} & \textbf{3.2} & 4.1 & 2.7 & 8.5 & 13.3 & 13.1 & 18.9 & 22.8 & 21.2 & 0.31 \\
\quad + recalibration & 1.9 & \textbf{2.0} & 2.3 & 2.1 & 2.5 & 2.1 & 2.2 & 3.4 & 4.2 & 2.9 & 8.5 & 13.2 & 12.8 & 18.1 & 21.7 & 20.2 & 1.00 \\
\quad + fusion & 2.7 & 2.7 & 3.0 & 2.8 & 3.1 & 2.8 & 2.9 & 3.8 & 4.4 & 3.4 & 8.2 & 12.4 & 12.2 & 14.3 & 13.4 & 14.7 & 1.15 \\
\quad + switching = full twin & 2.7 & 2.7 & 3.0 & 2.8 & 3.1 & 2.8 & 2.9 & 3.8 & 4.4 & 3.4 & 8.3 & 12.4 & 12.2 & 14.4 & 13.3 & 14.7 & 1.15 \\
LightGBM + online features, NI & 4.4 & 5.0 & 4.8 & 4.7 & 4.5 & 4.5 & 4.6 & 4.8 & 7.9 & 5.9 & \textbf{5.4} & \textbf{7.3} & \textbf{7.1} & \textbf{9.0} & \textbf{10.1} & \textbf{10.1} & 0.90 \\
Full twin, NASA POWER reference (archive) & 1.8 & 2.1 & 2.3 & 2.1 & 2.4 & 2.0 & 2.1 & 2.7 & 3.1 & 2.4 & 7.3 & 10.2 & 9.9 & 8.2 & 6.7 & 8.2 & 0.74 \\
\midrule
\multicolumn{18}{l}{\textit{Hong Kong (33), NASA POWER reference}}\\
Physics + scale (no training, static) & 8.1 & 7.3 & 10.6 & 9.2 & 7.6 & 8.9 & 9.8 & 10.5 & 8.0 & 8.2 & 11.6 & 16.5 & 16.0 & 23.2 & 28.6 & 28.4 & 12.15 \\
Extra Trees, raw sensor (static) & 5.4 & 6.3 & 7.2 & 6.1 & 5.5 & 5.9 & 7.6 & 8.1 & 5.4 & 5.5 & 9.5 & 12.0 & 12.8 & 18.9 & 22.9 & 23.8 & 4.53 \\
Extra Trees, raw sensor & \textbf{5.1} & \textbf{5.2} & \textbf{5.1} & \textbf{5.1} & \textbf{5.2} & \textbf{5.1} & 6.8 & 7.4 & \textbf{5.0} & \textbf{5.1} & 9.6 & 11.5 & 11.9 & 16.6 & 20.1 & 20.6 & 1.29 \\
\quad + repair & \textbf{5.1} & \textbf{5.2} & \textbf{5.1} & \textbf{5.1} & \textbf{5.2} & \textbf{5.1} & 5.9 & \textbf{6.3} & 6.7 & 5.9 & 9.6 & 11.5 & 11.9 & 16.3 & 19.9 & 19.0 & 1.29 \\
\quad + recalibration & 5.2 & 5.4 & 5.2 & 5.2 & 5.4 & 5.3 & 5.9 & 6.4 & 6.7 & 6.0 & 9.6 & 11.5 & 11.8 & 16.4 & 19.8 & 18.9 & 1.76 \\
\quad + fusion & 5.2 & 5.4 & 5.2 & 5.2 & 5.4 & 5.3 & 5.9 & 6.4 & 6.7 & 6.0 & 9.5 & 11.3 & 11.2 & 12.8 & 13.8 & 14.0 & 1.76 \\
\quad + switching = full twin & 5.2 & 5.4 & 5.2 & 5.2 & 5.4 & 5.3 & \textbf{5.8} & 6.4 & 6.7 & 6.0 & 9.4 & 11.2 & 10.4 & 10.8 & \textbf{10.6} & 11.6 & 1.78 \\
LightGBM + online features, NI & 6.1 & 6.3 & 6.4 & 6.2 & 6.1 & 6.1 & 6.2 & 6.7 & 8.7 & 7.7 & \textbf{7.7} & \textbf{9.2} & \textbf{8.6} & \textbf{10.1} & 10.9 & \textbf{10.8} & 1.24 \\
\bottomrule
\end{tabular}}
\end{table*}'''

# ====================================================================================================
# journal/tab_s12.tex
# ====================================================================================================
FILES['journal/tab_s12.tex'] = r'''
\begin{table}[!htbp]\centering\footnotesize
\caption{Model choice without self-tuning: median hourly nRMSE (\%) of every candidate on the validation fold (last quarter of the training year) and on the test period (static models).}\label{tab:s12}
\begin{tabular}{lcccccc}\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Learner & val. & test & val. & test & val. & test \\ \midrule
Hybrid (physics features) & 1.99 & 1.84 & 6.33 & 6.90 & 6.79 & 9.22 \\
Hybrid + time, LightGBM & 1.53 & 1.62 & 5.67 & 5.77 & 6.49 & 9.11 \\
Hybrid + time, CatBoost & 1.32 & 1.53 & 5.93 & 5.74 & 6.54 & 8.80 \\
Hybrid + time, XGBoost & 1.41 & 1.56 & 5.84 & 5.77 & 6.39 & 8.40 \\
Hybrid + time, Extra Trees (twin) & 1.32 & 1.54 & 5.15 & 5.44 & 6.01 & 8.93 \\
Black box, LightGBM & 2.89 & 1.96 & 5.05 & 5.79 & 6.60 & 8.00 \\
MLP (physics + time) & 2.75 & 1.80 & 6.33 & 5.59 & 6.29 & 9.88 \\
Mean of the seven & 1.35 & 1.54 & 5.34 & 5.52 & 6.16 & 8.19 \\
Stacked ensemble & 1.38 & 1.51 & 5.14 & 5.42 & 6.12 & 8.48 \\
\bottomrule\end{tabular}\end{table}'''

# ====================================================================================================
# journal/tab_sensorfree.tex
# ====================================================================================================
FILES['journal/tab_sensorfree.tex'] = r'''
\begin{table}[!t]
\caption{The twin without an on-site sensor. Twin driven only by online weather on the 38 systems where it exists, evaluated on measured power (median over systems; hourly nRMSE in \% of nameplate, daily and monthly nMAE in \% of the mean energy); static and with self-tuning started at the beginning of the test period.}
\label{tab:sensorfree}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{3}{c}{Australia (5)} & \multicolumn{3}{c}{Hong Kong (33)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Weather & Model & hourly & daily & monthly & hourly & daily & monthly \\
\midrule
NASA POWER & Physics + scale & 6.6 & 5.5 & 3.30 & 12.1 & 21.3 & 10.57 \\
 & Physics + scale, self-tuned & 6.4 & 4.9 & 0.92 & 11.4 & 16.7 & 2.13 \\
 & Local hybrid & 6.3 & 4.4 & 2.31 & 11.2 & 17.3 & 7.71 \\
 & Local hybrid, self-tuned & 6.2 & 4.5 & 0.68 & 11.2 & 16.0 & 1.75 \\
\midrule
Open-Meteo & Physics + scale & 9.1 & 11.2 & 8.56 & 14.4 & 25.9 & 13.73 \\
 & Physics + scale, self-tuned & 7.9 & 5.9 & 0.86 & 13.4 & 21.0 & 3.28 \\
 & Local hybrid & 7.7 & 5.2 & 2.15 & 14.3 & 21.2 & 9.80 \\
 & Local hybrid, self-tuned & 7.6 & 5.7 & 0.82 & 13.8 & 20.1 & 2.48 \\
\bottomrule
\end{tabular}}
\end{table}'''

# ====================================================================================================
# journal/tab_sghi_supp.tex
# ====================================================================================================
FILES['journal/tab_sghi_supp.tex'] = r'''
\begin{table}[!htbp]
\caption{Daily GHI error of the online sources (nRMSE, \% of mean daily GHI) against the on-site pyranometer at the two PV sites and against the nine ESMAP ground stations in Pakistan, and the bias of the annual PV yield computed from online weather at the stations. $^\dagger$Tier~1 station (thermopile pyranometer); the others use rotating shadowband irradiometers.}
\label{tab:sghi}
\centering\footnotesize
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Daily GHI error} & \multicolumn{2}{c}{Yield bias} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Site & Open-Meteo & NASA POWER & Open-Meteo & NASA POWER \\
\midrule
Alice Springs (PV site) & 11.4 & 9.5 &  &  \\
Hong Kong (PV site, 2023) & 32.7 & 28.7 &  &  \\
\midrule
Peshawar & 18.5 & 20.9 & $+17.0$ & $+20.7$ \\
Islamabad$^{\dagger}$ & 17.3 & 12.2 & $+10.1$ & $+6.9$ \\
Lahore & 20.9 & 13.0 & $+17.5$ & $+8.2$ \\
Multan & 18.2 & 10.0 & $+13.0$ & $+0.5$ \\
Bahawalpur$^{\dagger}$ & 15.3 & 8.1 & $+8.4$ & $-3.1$ \\
Quetta & 9.1 & 7.0 & $+2.2$ & $+2.7$ \\
Khuzdar & 8.3 & 5.2 & $-1.1$ & $-1.9$ \\
Hyderabad & 9.8 & 9.2 & $+0.3$ & $-6.6$ \\
Karachi & 14.4 & 11.9 & $+8.3$ & $+5.7$ \\
\bottomrule
\end{tabular}
\end{table}
'''

# ====================================================================================================
# journal/textalerts.tex
# ====================================================================================================
FILES['journal/textalerts.tex'] = r'''
Power alerts were evaluated on losses injected into the measured power of all 67 systems (Supplementary Table~S13). With the rule of Section~\ref{sec:alerts}, steps of $-10$ to $-50$\% were detected within 30 days in 88--98\% of the cases, mostly on the day of the step, and 30-day ramps in 84--96\% after a median of two days. The rule raised a median of 1.3 false alert episodes per month on unfaulted periods, so a deployment would confirm an alert over a longer window or by an operator. Applied to the self-tuned model, the same rule detected ramps later and less often, because the correction partly follows the loss; the twin therefore keeps a frozen copy for alerts. The sensor state is less reliable: rescaling was active on 78--100\% of the hours with an offset fault but also on 37--76\% of the hours with a healthy sensor, so the state ``recalibrated'' means that sensor and reference disagree, not that the sensor is faulty.'''

# ====================================================================================================
# journal/textbacktest.tex
# ====================================================================================================
FILES['journal/textbacktest.tex'] = r'''
The headline results rest on one test year per site. The selected design was thus re-trained and re-tested at DKASC, where a decade of data exists, on every pair of consecutive years with data (train on $Y$, test on $Y+1$) for the four fixed arrays, with one pipeline and one self-tuning rule for every column (Table~\ref{tab:backtest}). From 2017 to 2025, the self-tuned learner's median hourly nRMSE ranges from 1.43 to 2.42\% and its monthly energy error from 0.30 to 0.94\%; the 2025 test year used above (1.56\% for these four arrays) lies in the middle of this range. Self-tuning improved the hourly error in 30 of 31 array-years and the monthly error in all 31. The outlier is 2016, when the weather station delivered faulty irradiance for weeks (the monthly correlation between station GHI and array power fell to 0.68 in June 2016, against more than 0.99 in normal months), so that the hourly error of every model without the sensor-health layer rose to 9.2--9.4\%. After all analysis choices had been frozen, the design was evaluated once on DKASC data from 1 January to 11 February 2026, which had not been used before: the self-tuned learner reached a median hourly nRMSE of 1.13\% on all five arrays and a January energy error of 0.42\%, within the range of the backtest.
'''

# ====================================================================================================
# journal/textdisclayer.tex
# ====================================================================================================
FILES['journal/textdisclayer.tex'] = r'''
Its cost in normal years depends on the reference: it is small with NASA POWER and largest with the previous-day NWP run (Section~\ref{sec:rq3}), because the fusion pulls a healthy sensor towards a reference that is less accurate than the sensor itself. The recalibration rule is the weak part of the layer, because the ratio of a healthy sensor to online weather leaves its band too often for rescaling to serve as a diagnosis. A deployment should therefore enable rescaling only where validation shows a benefit, use the best available live reference, and treat a persistent disagreement as a prompt for inspection rather than as a correction.
'''

# ====================================================================================================
# journal/textintervals.tex
# ====================================================================================================
FILES['journal/textintervals.tex'] = r'''
Table~\ref{tab:intervals} and Fig.~\ref{fig:intervals} examine the prediction intervals. Built from the recent errors alone, the 80\% intervals under-cover: their median coverage (PICP) is 0.75, 0.73 and 0.77, and all 67 systems lie below the nominal level. With the adaptive conformal update, the median coverage is 0.80, 0.80 and 0.79, every system lies within two points of the nominal level (0.789--0.801), and the 50, 70 and 90\% intervals are equally well calibrated in the marginal sense (Fig.~\ref{fig:intervals}a). This comes with a wider interval (4.5, 16.3 and 16.8\% of nameplate at the 80\% level) and a Winkler score that ACI worsens (increases) by 1--11\% relative to the uncorrected intervals, in exchange for nominal coverage. A quantile-regression baseline (LightGBM with quantile loss on the same features) is sharp but covers only 44--56\% of hours. Conformalized quantile regression with the same ACI update (CQR + ACI) also reaches nominal coverage (0.79--0.80) and has a lower Winkler score than the twin's intervals in Hong Kong (17.7 against 20.6), about the same in Australia (6.1 against 6.2) and a higher one in Brazil (29.9 against 24.1), where its training year was incomplete. The step size $\eta=0.005$ follows common practice~\cite{gibbs2021}; values from 0.001 to 0.02 give coverage of 0.78--0.80 and scores within 3\% (Supplementary Table~S7).

The guarantee of ACI is marginal over time, not conditional, and the conditional coverage shows it (Fig.~\ref{fig:intervals}b,c). The twin's 80\% intervals over-cover clear hours (0.80--0.90) and under-cover overcast hours with $k_t<0.3$ (0.54 in Australia, 0.65 in Hong Kong, 0.73 in Brazil) and the early morning (0.48--0.77 before 10:00), because the interval is a multiple of the predicted power and is therefore narrowest when the relative error is largest. CQR + ACI, whose interval width depends on the inputs, is closer to nominal in every bin (0.75--0.98). Users who act on hourly intervals in cloudy conditions are better served by the input-dependent CQR variant, which the twin can compute with the same online update; for energy over a day or more, the marginal calibration of the simpler intervals suffices.

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_intervals.pdf}
\caption{Calibration of the prediction intervals. (a) Observed against nominal coverage (median over systems) of the twin's intervals from recent errors and with adaptive conformal inference (ACI). (b, c) Coverage of the 80\% interval by clearness index and by time of day for the twin with ACI and for conformalized quantile regression with ACI (bars: median; whiskers: interquartile range over systems; dotted line: nominal level).}
\label{fig:intervals}
\end{figure*}
'''

# ====================================================================================================
# journal/textmodels.tex
# ====================================================================================================
FILES['journal/textmodels.tex'] = r'''
With self-tuning, the physics-residual Extra Trees had the lowest median validation error at all three sites (1.31, 4.78 and 5.93\%) and was chosen as the learner of the twin. System by system it was better than the stack on 23 of 33 rooftops in Hong Kong (Holm-adjusted $p=0.004$) and on 3 of 5 arrays in Australia, but only on 9 of 29 plants in Brazil, where the median favours it by 0.21 points although most plants favour the stack. On the test period the stack was 0.01--0.34 points better. The test period must not inform the choice, so the twin keeps Extra Trees and the stack is reported only as an ablation. Time features mattered more than the choice among tree learners: without them, the physics-feature hybrid was 0.6--1.3 points worse on validation. The MLP was unstable on the short validation quarter in Australia. On the test period the four physics-residual tree learners with time features were within 0.4 points of each other, so the choice among them matters little.
'''

# ====================================================================================================
# journal/textrealfault.tex
# ====================================================================================================
FILES['journal/textrealfault.tex'] = r'''
The DKASC record contains a real sensor failure in mid-2016 (Section~\ref{sec:rq1}). In the 2015/2016 backtest, the full twin with the sensor-health layer, using the settings selected for Australia and the archived online weather of that year as reference, cut the hourly nRMSE from 9.2 to 2.9\% and the monthly energy error from 3.6 to 0.5\% (Table~\ref{tab:backtest}), the level of a normal year. In the seven years without a station fault, the median cost of the layer over the arrays of a year was 0.0--1.1 points of hourly nRMSE (0.05 over all 28 array-years) and at most 0.85 points of monthly energy error, with the largest cost in 2025, when the reference was the live NWP run. Averaged over all 31 array-years, the twin with the layer is more accurate than without it (2.46 against 2.76\% hourly, 0.84 against 0.96\% monthly), but without the fault year it is less accurate (2.41 against 2.08\% and 0.87 against 0.68\%). Whether the layer is worth enabling at a site therefore depends on how often its sensor fails, on how quickly a failure would otherwise be noticed, and on the quality of the available reference.
'''

# ====================================================================================================
# journal/textrobust.tex
# ====================================================================================================
FILES['journal/textrobust.tex'] = r'''
Table~\ref{tab:robust} and Fig.~\ref{fig:robust} decompose the sensor-health layer on the 38 systems with online weather. The clean-trained learner is the twin's Extra Trees in every row, and every configuration is self-tuned unless it is marked static, so that the table isolates the layer. Australia uses the live reference (the previous-day NWP run) and Hong Kong NASA POWER; the Australian twin with NASA POWER is shown for comparison.

\textit{Errors that self-tuning absorbs.} A $-15$\% calibration offset raised the hourly nRMSE of the static learner in Australia from 1.5 to 7.3\%, but the self-tuned learner on the same faulty sensor stayed at 2.3\%. Offsets, drift, soiling of the dome and the levelling error cost the self-tuned learner at most 1.0 point at either site. These errors scale the irradiance by a factor that changes slowly, and the hourly factor $c_t$ follows them. For this group the full layer brought no gain (2.7--3.1\% in Australia, 5.2--5.4\% in Hong Kong). A comparison of the twin with a static model would therefore have overstated the value of the layer.

\textit{Errors that need the layer.} Under 2-dB noise, the self-tuned learner on the raw sensor reached 24.6\% in Australia and 20.1\% in Hong Kong, and the full twin 13.3 and 10.6\%, about half the error (95\% day-block bootstrap interval of the median reduction: 10.8--12.6 points in Australia and 9.2--10.6 points in Hong Kong). Time-correlated noise gave a similar result. Spikes (2.9 against 4.0\% in Australia, 5.8 against 6.8\% in Hong Kong) and frozen readings (3.8 against 4.6\% and 6.4 against 7.4\%) were also handled better, although for spikes in Australia the bootstrap interval of the difference just includes zero. With gaps and dropouts the raw-sensor model has no prediction for the missing hours, whereas the twin predicts every hour (3.4--4.4\% and 6.0--6.7\%). The ablation rows show where the gain comes from. Repair and recalibration hardly changed the error under noise (22.8 and 21.7\% in Australia), fusion with the online reference roughly halved it, and switching to the noise-robust ensemble removed a further 3.2 points in Hong Kong ($\tau=0.95$) but almost nothing in Australia, where the selected threshold ($\tau=0.3$) is reached only by the noisiest sensors.

\textit{Choice of the reference.} Under heavy noise the reference decides the result. With the live NWP reference in Australia, the online-feature baseline trained with noise injection was better than the twin (10.1 against 13.3\% at 2~dB), because a previous-day forecast is a weak substitute for a sensor. With NASA POWER, which arrives days later, the twin reached 6.7\% and was better than the same baseline (7.4\%). In Hong Kong the twin and the baseline were close under heavy noise (10.6 against 10.9\% at 2~dB, bootstrap interval of the difference $-0.84$ to $-0.02$ points; 11.6 against 10.8\% with correlated noise). The advantage of the twin over this baseline is that it keeps the clean-trained learner while the sensor is healthy: 2.7 against 4.4\% in Australia and 5.2 against 6.1\% in Hong Kong.

\textit{Cost and limits.} With a healthy sensor the full twin was less accurate than the self-tuned learner on the raw sensor: by 1.3 points of hourly nRMSE in Australia with the live reference (0.5 with NASA POWER) and 0.2 points in Hong Kong. The monthly energy error rose from 0.31 to 1.15\% in Australia (0.74\% with NASA POWER) and from 1.29 to 1.78\% in Hong Kong. The persistence rule reduced this cost compared with rescaling on every excursion (Supplementary Table~S6), but rescaling was still active on 55\% of the healthy hours with the live reference, 37\% with NASA POWER and 76\% in Hong Kong. The ratio of a healthy sensor to online weather simply leaves a 5\% band too often for the rule to be specific. In Hong Kong the test data favoured ``repair only'' (5.1\% clean, 10.0\% at 2~dB), which validation had ranked second. Two error types defeated every configuration: a logger clock one hour late (11--14\%) and morning shading of the sensor (8--10\%). Both make the sensor differ from the array in a way that neither a scale factor nor the online reference can correct, and the online-feature baseline, whose online inputs are unaffected, was the most accurate model for them.

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{figures/fig_robust.pdf}
\caption{Self-tuned models under sensor noise and faults (median hourly nRMSE over systems; shading and whiskers: interquartile range): Extra Trees on the raw sensor, LightGBM with online features trained with noise injection (NI), and the full twin. *Gaps and dropouts: the raw-sensor model covers only the hours with a reading; clock: logger one hour late.}
\label{fig:robust}
\end{figure*}
'''

# ====================================================================================================
# make_fig_pakistan.py
# ====================================================================================================
FILES['make_fig_pakistan.py'] = r'''
"""Supplementary Fig. S2: online weather against the nine ESMAP ground stations in Pakistan."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
G, FIG = "paper_out/generic", "journal/figures"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlesize": 9, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.2})
SC = {"DKASC": "#d55e00", "HKUST": "#1f4e79", "BR-PVGen": "#009e73"}; SL = {"DKASC": "Australia", "HKUST": "Hong Kong", "BR-PVGen": "Brazil"}
import os
FIG='journal/figures'
W=6.6
cities = ["Peshawar", "Islamabad", "Lahore", "Multan", "Bahawalpur", "Quetta", "Khuzdar", "Hyderabad", "Karachi"]
# ---------- Pakistan: online weather vs nine ground stations
T = {c: pd.read_csv(f"paper_out/pakistan/{c}_online_vs_ground.csv", index_col=0) for c in cities}
E = pd.read_csv("paper_out/pakistan/economics.csv").set_index("city").loc[cities]
seas = ["Winter (Dec-Feb)", "Spring (Mar-May)", "Monsoon (Jun-Sep)", "Autumn (Oct-Nov)"]; cols = ["#1f4e79", "#56b4e9", "#009e73", "#e69f00"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
x = np.arange(len(cities))
for j, (s, c) in enumerate(zip(seas, cols)):
    ax[0].bar(x + (j - 1.5) * .2, [T[k].loc["Open-Meteo", f"MBE {s}"] for k in cities], .19, color=c, label=s.split(" ")[0], hatch=["", "////", "....", "xxxx"][j], edgecolor="k", lw=.3)
    ax[0].scatter(x + (j - 1.5) * .2, [T[k].loc["NASA POWER", f"MBE {s}"] for k in cities], s=8, color="k", marker="D", zorder=3, label="NASA POWER" if j == 0 else None)
ax[0].axhline(0, color="k", lw=.5); ax[0].set_xticks(x, cities, rotation=35, ha="right", fontsize=7.5); ax[0].set_ylabel("Online GHI bias (%)")
ax[0].legend(frameon=False, ncol=5, fontsize=6.3, loc="upper center", columnspacing=.7, handletextpad=.3, handlelength=1.2); ax[0].set_ylim(-14, 42); ax[0].grid(axis="y", alpha=.25, lw=.4)
ax[0].set_title("(a) Seasonal GHI bias (bars: Open-Meteo)")
ax[0].axvspan(-.5, 4.5, color="#999999", alpha=.08, lw=0); ax[0].text(2, -12.5, "Punjab and Khyber Pakhtunkhwa", ha="center", fontsize=6.8, color="#555555")
ax[1].barh(x - .19, E.bias_OM, .36, color="#e69f00", label="Open-Meteo", edgecolor="k", lw=.3); ax[1].barh(x + .19, E.bias_NASA, .36, color="#56b4e9", label="NASA POWER", hatch="////", edgecolor="k", lw=.3)
ax[1].axvline(0, color="k", lw=.5); ax[1].set_yticks(x, cities, fontsize=7.5); ax[1].invert_yaxis(); ax[1].set_xlabel("Bias of annual PV yield (%)")
ax[1].legend(frameon=False, fontsize=6.8, loc="lower right"); ax[1].grid(axis="x", alpha=.25, lw=.4); ax[1].set_title("(b) Yield a sensor-free calculator would promise")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_pakistan.pdf"); plt.close(fig)
'''

# ====================================================================================================
# make_figs_v10.py
# ====================================================================================================
FILES['make_figs_v10.py'] = r'''
"""figures: medians with interquartile ranges, double-column width (190 mm), Type 42 fonts,
Okabe-Ito palette. fig_accuracy, fig_forecast, fig_robust (noise + faults, from robust_v3), fig_intervals (reliability and
conditional coverage, from intervals_v10)."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
G, FIG = "paper_out/generic", "journal/figures"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlesize": 9, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.2})
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7f7f7f"}
SC = {"DKASC": OI["verm"], "HKUST": OI["blue"], "BR-PVGen": OI["green"]}; SL = {"DKASC": "Australia", "HKUST": "Hong Kong", "BR-PVGen": "Brazil"}
W = 7.48
q1 = lambda s: s.quantile(.25); q3 = lambda s: s.quantile(.75)
which = sys.argv[1:] or ["accuracy", "forecast", "robust", "intervals"]
if "accuracy" in which:
    ra = pd.read_csv(f"{G}/robust_accuracy.csv"); x3 = pd.read_csv(f"{G}/cross3_accuracy_onsite.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for s in SC:
        c = SC[s]; p0 = x3[(x3.site == s) & (x3.method == "Physics only")].nRMSE.median(); p1 = x3[(x3.site == s) & (x3.method == "Physics + 1-wk scale")].nRMSE.median()
        ax[0].plot([0.5, 1], [p0, p1], color=c, marker="^", ms=3.5)
        for m, ls, mk in [("Transfer + fine-tune", "-", "o"), ("Local hybrid", "--", "s"), ("Local black box", ":", "x")]:
            gg = ra[(ra.site == s) & (ra.method == m)].groupby("weeks").nRMSE; g = gg.median(); ax[0].plot(g.index, g.values, color=c, ls=ls, marker=mk, ms=3)
            if m == "Transfer + fine-tune":
                ax[0].fill_between(g.index, gg.quantile(.25).values, gg.quantile(.75).values, color=c, alpha=.15, lw=0)
                ax[0].text(g.index[-1] * 1.12, g.values[-1], {"DKASC": "AU", "HKUST": "HK", "BR-PVGen": "BR"}[s], fontsize=6.5, va="center", color=c)
    h = [Line2D([], [], color=SC[s], lw=1.5, label=SL[s]) for s in SC] + [Line2D([], [], color="k", marker="^", ms=3.5, label="Physics (0 / 1 wk)"),
         Line2D([], [], color="k", marker="o", ms=3, label="Transfer + fine-tune"), Line2D([], [], color="k", ls="--", marker="s", ms=3, label="Local hybrid"),
         Line2D([], [], color="k", ls=":", marker="x", ms=3, label="Local black box")]
    ax[0].set_xscale("log"); ax[0].set_xlim(0.4, 80); ax[0].set_xticks([0.5, 1, 2, 4, 8, 16, 52], ["0", "1", "2", "4", "8", "16", "52"]); ax[0].set_xlabel("Weeks of local data"); ax[0].set_ylabel("Hourly nRMSE (%)")
    ax[0].legend(handles=h, frameon=False, ncol=2, fontsize=7); ax[0].set_ylim(0, 25); ax[0].grid(alpha=.25, lw=.4); ax[0].set_title("(a) Accuracy vs local data")
    src = [("onsite", "On-site sensors", OI["grey"]), ("openmeteo", "Open-Meteo", OI["orange"]), ("nasa", "NASA POWER", OI["sky"])]
    for i, (sn, lab, col) in enumerate(src):
        dd = pd.read_csv(f"{G}/daily_accuracy_{sn}.csv"); S = [dd[(dd.site == s) & (dd.method == "Local hybrid")].daily_nRMSE for s in ["DKASC", "HKUST"]]
        v = [x.median() for x in S]; lo = [x.median() - x.quantile(.25) for x in S]; hi = [x.quantile(.75) - x.median() for x in S]
        xx = np.arange(2) + (i - 1) * .27
        ax[1].bar(xx, v, .25, color=col, label=lab, hatch=["", "////", "...."][i], edgecolor="k", lw=.4, yerr=[lo, hi], error_kw=dict(lw=.6, capsize=1.5))
        for x_, vv, hh in zip(xx, v, hi): ax[1].text(x_, vv + hh + .6, f"{vv:.1f}", ha="center", fontsize=6.5)
    ax[1].set_xticks([0, 1], ["Australia", "Hong Kong"]); ax[1].set_ylabel("Daily energy error (%)"); ax[1].set_ylim(0, 36); ax[1].legend(frameon=False, loc="upper left")
    ax[1].grid(axis="y", alpha=.25, lw=.4); ax[1].set_title("(b) Weather source (local model)")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_accuracy.pdf"); plt.close(fig)
if "forecast" in which:
    fn = pd.read_csv(f"{G}/forecast_v2_nwp.csv"); fn = fn[~fn.self_tuning]; fm = pd.read_csv(f"{G}/forecast_v2.csv"); fm = fm[~fm.self_tuning]
    tn = pd.read_csv(f"{G}/forecast_dl_nwp.csv"); H = [1, 6, 24]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for k, (m, c, ls, mk) in enumerate([("Persistence", OI["grey"], "--", "o"), ("NWP + physics", OI["green"], "-.", "^"), ("Stacked ensemble", OI["verm"], "-", "D"), ("Extra Trees", OI["blue"], "-", "v")]):
        S = [fn[(fn.model == m) & (fn.h == h)].nRMSE for h in H]; v = np.array([s.median() for s in S])
        ax[0].errorbar(np.arange(3) + (k - 2) * .06, v, yerr=[v - np.array([s.quantile(.25) for s in S]), np.array([s.quantile(.75) for s in S]) - v], color=c, ls=ls, marker=mk, ms=3.5, lw=1.1, elinewidth=.6, capsize=1.5, label=m)
    S = [tn[tn.h == h].nRMSE for h in H]; v = np.array([s.median() for s in S])
    ax[0].errorbar(np.arange(3) + .18, v, yerr=[v - np.array([s.quantile(.25) for s in S]), np.array([s.quantile(.75) for s in S]) - v], color=OI["purple"], marker="x", ms=3.5, lw=1.1, elinewidth=.6, capsize=1.5, label="Transformer")
    ax[0].set_xticks(range(3), ["1 h", "6 h", "24 h"]); ax[0].set_ylabel("Hourly nRMSE (%)"); ax[0].set_title("(a) Australia, with NWP forecasts")
    ax[0].legend(frameon=False, fontsize=6.2, loc="lower center", ncol=2); ax[0].grid(alpha=.25, lw=.4); ax[0].set_ylim(0, 15)
    sites = [("DKASC", "Australia"), ("HKUST", "Hong Kong"), ("BR-PVGen", "Brazil")]
    P = fm.pivot_table(index=["site", "system", "h"], columns="model", values="nRMSE"); PN = fn.pivot_table(index=["system", "h"], columns="model", values="nRMSE")
    for j, h in enumerate(H):
        S = [((1 - P.loc[(s, slice(None), h), "Extra Trees"] / P.loc[(s, slice(None), h), "Persistence"]) * 100) for s, _ in sites]
        v = np.array([x.median() for x in S]); e = [v - np.array([x.quantile(.25) for x in S]), np.array([x.quantile(.75) for x in S]) - v]
        ax[1].bar(np.arange(3) + (j - 1) * .26, v, .25, color=[OI["sky"], OI["blue"], OI["verm"]][j], label=f"{h} h", hatch=["", "////", "...."][j], edgecolor="k", lw=.3, yerr=e, error_kw=dict(lw=.6, capsize=1.5))
    v = [float(((1 - PN.xs(h, level="h")["Extra Trees"] / PN.xs(h, level="h")["Persistence"]) * 100).median()) for h in H]
    ax[1].scatter(np.array([-.26, 0, .26]), v, color="k", marker="*", s=30, zorder=3, label="Australia + NWP")
    ax[1].axhline(0, color="k", lw=.5); ax[1].set_xticks(range(3), [l for _, l in sites]); ax[1].set_ylabel("Skill vs persistence (%)")
    ax[1].set_title("(b) Skill of Extra Trees"); ax[1].legend(frameon=False, fontsize=6.6, ncol=2, loc="upper right"); ax[1].grid(axis="y", alpha=.25, lw=.4); ax[1].set_ylim(0, 50)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_forecast.pdf"); plt.close(fig)
if "robust" in which:
    r = pd.read_csv(f"{G}/robust_v3.csv"); r = r[r.stage == "test"]
    SEL = json.load(open(f"{G}/robust_v3_selected.json"))
    MOD = [("Stacked, raw sensor", "Self-tuned Extra Trees, raw sensor", OI["grey"], "--", "o"), ("LightGBM + online features", "LightGBM + online features (NI)", OI["orange"], "-.", "s"),
           ("TWIN", "Twin (sensor-health layer)", OI["blue"], "-", "D")]
    NZ = ["none", "10 dB", "5 dB", "2 dB", "2 dB AR"]; NZL = ["clean", "10 dB", "5 dB", "2 dB", "2 dB\nAR"]
    FK = ["none", "bias -15%", "bias +10%", "drift +1%/month", "spikes", "stuck", "missing", "soiling", "shading", "cosine", "time shift", "dropouts"]
    FKL = ["none", "$-15$%", "$+10$%", "drift", "spikes", "frozen", "gaps*", "soiling", "shading", "cosine", "clock", "dropouts*"]
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.9), gridspec_kw={"width_ratios": [1, 2.3]})
    for row, (site, ref, lab) in enumerate([("DKASC", "NWP (live)", "Australia (live NWP reference)"), ("HKUST", "NASA POWER", "Hong Kong (NASA POWER reference)")]):
        d = r[(r.site == site) & (r.ref == ref)]; tw = f"Twin [{SEL[site]}]"
        for k, (m, ml, c, ls, mk) in enumerate(MOD):
            mm = tw if m == "TWIN" else m; g = d[d.model == mm].groupby("cond").nRMSE
            v = g.median().reindex(NZ); lo = g.quantile(.25).reindex(NZ); hi = g.quantile(.75).reindex(NZ)
            ax[row, 0].plot(range(len(NZ)), v.values, color=c, ls=ls, marker=mk, ms=3, label=ml); ax[row, 0].fill_between(range(len(NZ)), lo.values, hi.values, color=c, alpha=.15, lw=0)
            v = g.median().reindex(FK); lo = g.quantile(.25).reindex(FK); hi = g.quantile(.75).reindex(FK); xx = np.arange(len(FK)) + (k - 1) * .27
            ax[row, 1].bar(xx, v.values, .26, color=c, edgecolor="k", lw=.3, hatch=["", "////", ""][k], yerr=[v.values - lo.values, hi.values - v.values], error_kw=dict(lw=.5, capsize=1.2), label=ml)
        ax[row, 0].set_xticks(range(len(NZ)), NZL); ax[row, 0].set_ylabel("Hourly nRMSE (%)"); ax[row, 0].grid(alpha=.25, lw=.4); ax[row, 0].set_title(f"({'ac'[row]}) {lab}: noise", fontsize=8.5)
        ax[row, 1].set_xticks(range(len(FK)), FKL, rotation=30, ha="right"); ax[row, 1].grid(axis="y", alpha=.25, lw=.4); ax[row, 1].set_title(f"({'bd'[row]}) {lab}: faults", fontsize=8.5)
        ax[row, 0].set_ylim(0, None); ax[row, 1].set_ylim(0, None)
    h_, l_ = ax[0, 1].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{FIG}/fig_robust.pdf"); plt.close(fig)
if "intervals" in which:
    R = pd.read_csv(f"{G}/intervals_v10.csv"); C = pd.read_csv(f"{G}/intervals_v10_cond.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    for s in SC:
        for meth, ls, mk in [("recent errors", "--", "o"), ("ACI", "-", "D")]:
            g = R[(R.site == s) & (R.method == meth)].groupby("level").coverage.median()
            ax[0].plot(g.index, g.values, color=SC[s], ls=ls, marker=mk, ms=3)
    ax[0].plot([0.45, 0.95], [0.45, 0.95], color="k", lw=.6); ax[0].set_xlabel("Nominal coverage"); ax[0].set_ylabel("Observed coverage"); ax[0].set_title("(a) Reliability")
    ax[0].legend(handles=[Line2D([], [], color=SC[s], label=SL[s]) for s in SC] + [Line2D([], [], color="k", ls="--", marker="o", ms=3, label="recent errors"), Line2D([], [], color="k", marker="D", ms=3, label="ACI")], frameon=False, fontsize=6.5)
    ax[0].grid(alpha=.25, lw=.4)
    for j, (bins, ttl) in enumerate([(["kt<0.3", "0.3-0.6", "kt>=0.6"], "(b) By clearness index"), (["before 10 h", "10-14 h", "after 14 h"], "(c) By time of day")]):
        for k, s in enumerate(SC):
            for mi, (meth, hatch) in enumerate([("Twin, ACI", ""), ("CQR + ACI", "////")]):
                g = C[(C.site == s) & (C.method == meth)].groupby("bin").coverage
                v = g.median().reindex(bins); lo = g.quantile(.25).reindex(bins); hi = g.quantile(.75).reindex(bins)
                xx = np.arange(3) + (k - 1) * .28 + (mi - .5) * .13
                ax[j + 1].bar(xx, v.values, .12, color=SC[s], hatch=hatch, edgecolor="k", lw=.3, yerr=[v.values - lo.values, hi.values - v.values], error_kw=dict(lw=.5, capsize=1))
        ax[j + 1].axhline(0.8, color="k", lw=.6, ls=":"); ax[j + 1].set_xticks(range(3), [b.replace("kt", "$k_t$").replace(">=", r"$\geq$") for b in bins]); ax[j + 1].set_ylim(0.4, 1.0)
        ax[j + 1].set_title(ttl); ax[j + 1].grid(axis="y", alpha=.25, lw=.4)
    ax[1].set_ylabel("Coverage of 80% interval")
    fig.legend(handles=[matplotlib.patches.Patch(facecolor="w", edgecolor="k", label="Twin, ACI (bars b, c)"), matplotlib.patches.Patch(facecolor="w", edgecolor="k", hatch="////", label="CQR + ACI (bars b, c)")], frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.62, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{FIG}/fig_intervals.pdf"); plt.close(fig)
print("ok", which)
'''

# ====================================================================================================
# make_figs_v11.py
# ====================================================================================================
FILES['make_figs_v11.py'] = r'''
"""figures: pairwise Diebold-Mariano heatmaps (nowcast per site, forecast per horizon) and one test week of
24-h-ahead forecasts with 80% intervals. Same style as make_figs_v10.py (190 mm, Type 42 fonts, Okabe-Ito colours)."""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
G, FIG = "paper_out/generic", "journal/figures"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7f7f7f"}
W = 7.48
which = sys.argv[1:] or ["dmn", "dmf", "week"]

def heat(ax, R, order, title, vmax, show_y=True):
    M = R.pivot(index="row", columns="col", values="dm").reindex(index=order, columns=order)
    Q = R.pivot(index="row", columns="col", values="p_bh").reindex(index=order, columns=order)
    A = M.values.astype(float)
    im = ax.imshow(np.clip(A, -vmax, vmax), cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax))
    for i in range(len(order)):
        for j in range(len(order)):
            if i == j or not np.isfinite(A[i, j]): continue
            star = "*" if Q.values[i, j] < 0.05 else ""
            txt = f"{A[i, j]:.1f}{star}" if abs(A[i, j]) < 99.5 else f"{A[i, j]:.0f}{star}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.2, color="white" if abs(A[i, j]) > 0.6 * vmax else "black")
    ax.set_xticks(range(len(order)), order, rotation=55, ha="right"); ax.set_yticks(range(len(order)), order if show_y else [""] * len(order))
    ax.set_title(title); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    return im

if "dmn" in which or "dmf" in which:
    R = pd.read_csv(f"{G}/dm_v11.csv")
if "dmn" in which:
    NO = ["Twin", "Twin, static", "Hybrid LightGBM", "LightGBM", "XGBoost", "Random forest", "MLP", "PVUSA", "Physics + scale"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.95))
    for k, (s, lab) in enumerate([("DKASC", "(a) Australia (5 arrays)"), ("HKUST", "(b) Hong Kong (33 rooftops)"), ("BR-PVGen", "(c) Brazil (29 plants)")]):
        im = heat(ax[k], R[R.panel == f"nowcast {s}"], NO, lab, 10, show_y=(k == 0))
    cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.set_label("DM statistic (negative: row model better)", fontsize=7)
    fig.savefig(f"{FIG}/fig_dm_nowcast.pdf"); plt.close(fig)
if "dmf" in which:
    FO = ["Extra Trees", "Stacked ensemble", "LightGBM", "CatBoost", "MLP", "Transformer", "NWP + physics", "Persistence"]
    FL = {"Extra Trees": "Twin (Extra Trees)", "Stacked ensemble": "Stacked", "Transformer": "Transformer (PI)", "NWP + physics": "NWP + physics core"}
    R2 = R[R.panel.str.startswith("forecast")].copy(); R2["row"] = R2.row.replace(FL); R2["col"] = R2.col.replace(FL); FO2 = [FL.get(m, m) for m in FO]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.85))
    for k, h in enumerate([1, 6, 24]):
        im = heat(ax[k], R2[R2.panel == f"forecast {h} h"], FO2, f"({'abc'[k]}) {h} h ahead", 10, show_y=(k == 0))
    cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.set_label("DM statistic (negative: row model better)", fontsize=7)
    fig.savefig(f"{FIG}/fig_dm_forecast.pdf"); plt.close(fig)

def aci_band(p, y, h, alpha=0.2, eta=0.005, win=24 * 14):
    """Causal 80% interval: quantiles of relative residuals over the past 14 days of targets already observed at issue
    time (issue index, target = index + h), with the adaptive conformal update of the level."""
    idx = p.index; rel = ((y - p) / p.where(p > 0.05)).values
    lo = np.full(len(p), np.nan); hi = np.full(len(p), np.nan); a = alpha; tpos = idx.asi8
    hist = []
    for i in range(len(p)):
        # residuals whose target time <= issue time t: issue s with s + h <= t
        while hist and hist[0][0] < tpos[i] - win * 3600 * 10**6: hist.pop(0)
        r = [v for (t, v) in hist if t + h * 3600 * 10**6 <= tpos[i]]
        if len(r) >= 30 and np.isfinite(p.iloc[i]):
            ql, qh = np.quantile(r, [a / 2, 1 - a / 2]); lo[i] = p.iloc[i] * (1 + ql); hi[i] = p.iloc[i] * (1 + qh)
            if np.isfinite(y.iloc[i]): a = float(np.clip(a + eta * (alpha - float(not (lo[i] <= y.iloc[i] <= hi[i]))), 0.01, 0.99))
        if np.isfinite(rel[i]): hist.append((tpos[i], rel[i]))
    return pd.Series(lo, idx).clip(lower=0), pd.Series(hi, idx).clip(upper=1.2)

if "week" in which:
    FC = pd.read_pickle(f"{G}/forecast_v11_nwp_pred.pkl"); TR = pd.read_pickle(f"{G}/forecast_dl11_nwp_pred.pkl")
    ARR = os.environ.get("ARR", "A4"); h = 24; WEEK = os.environ.get("WEEK", "")
    F = FC[("DKASC", ARR, h)].copy(); F["Transformer"] = TR[("DKASC", ARR, h)].reindex(F.index)
    F = F.asfreq("h"); F["test"] = F.test.fillna(False).astype(bool)
    M = [("Extra Trees", "Twin (Extra Trees + NWP)", OI["blue"]), ("Stacked ensemble", "Stacked ensemble + NWP", OI["verm"]),
         ("Transformer", "Physics-informed transformer + NWP", OI["green"]), ("NWP + physics", "NWP through the physics core", OI["orange"])]
    bands = {m: aci_band(F[m], F.y, h) for m, _, _ in M}
    tgt = F.index + pd.Timedelta(hours=h)
    if WEEK: t0 = pd.Timestamp(WEEK, tz=F.index.tz)
    else:   # the test week with the most day-to-day variability of daily energy (a cloudy, changeable week)
        yy = pd.Series(F.y.values, index=tgt); de = yy.resample("D").sum(); nd = yy.notna().resample("D").sum()
        full = (nd >= 8)
        for m_, _, _ in M: full &= pd.Series(F[m_].values, index=tgt).notna().resample("D").sum() >= 8
        ok7 = full.astype(int).rolling(7).sum() == 7
        v = (de.rolling(7).std() / de.rolling(7).mean()).where(ok7)
        tt = tgt[F.test.values]; t0 = v[(v.index > tt[0] + pd.Timedelta(days=30)) & (v.index < tt[-1])].idxmax() - pd.Timedelta(days=6)
    sel = (tgt >= t0) & (tgt < t0 + pd.Timedelta(days=7))
    fig, ax = plt.subplots(4, 1, figsize=(W, 6.2), sharex=True)
    for k, (m, lab, c) in enumerate(M):
        lo, hi = bands[m]; x = tgt[sel]
        cov = ((F.y >= lo) & (F.y <= hi))[F.test & F.y.notna() & lo.notna() & (F[m] > 0.01)].mean()
        z = lambda a: np.nan_to_num(np.asarray(a, float))          # night hours (no daylight target) drawn as zero
        ax[k].fill_between(x, z(lo[sel]) * 100, z(hi[sel]) * 100, color=c, alpha=.25, lw=0, label="80% interval")
        ax[k].plot(x, z(F.y[sel]) * 100, color="k", lw=.9, label="Measured")
        ax[k].plot(x, z(F[m][sel]) * 100, color=c, lw=1.1, label="Forecast")
        e = (F[m] - F.y)[sel].dropna(); ax[k].set_title(f"({'abcd'[k]}) {lab}: week nRMSE {np.sqrt((e**2).mean())*100:.1f}%, test-year coverage {cov:.2f}", loc="left")
        ax[k].set_ylabel("Power (% of\nnameplate)"); ax[k].set_ylim(0, 105); ax[k].grid(alpha=.25, lw=.4)
        if k == 0: ax[k].legend(frameon=False, ncol=3, loc="upper right")
    ax[-1].set_xlabel(f"Target time (local), DKASC array {ARR}, {x[0].strftime('%d %b')} to {(x[-1]).strftime('%d %b %Y')}")
    import matplotlib.dates as mdates
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=F.index.tz))
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_week.pdf"); plt.close(fig)
    print("week from", t0)

if "overlay" in which:
    # one window: measured power (black) and the forecasts of all eight models, distinguished by line style and marker
    import matplotlib.dates as mdates
    FC = pd.read_pickle(f"{G}/forecast_v11_nwp_pred.pkl"); TR = pd.read_pickle(f"{G}/forecast_dl11_nwp_pred.pkl")
    ARR = os.environ.get("ARR", "A4"); h = int(os.environ.get("H", "1"))
    F = FC[("DKASC", ARR, h)].copy(); F["Transformer"] = TR[("DKASC", ARR, h)].reindex(F.index)
    F = F.asfreq("h"); F["test"] = F.test.fillna(False).astype(bool)
    M = [("Extra Trees", "Twin (Extra Trees), proposed", OI["blue"], "-", None),
         ("Stacked ensemble", "Stacked ensemble", OI["verm"], "--", "o"),
         ("LightGBM", "LightGBM", OI["green"], "-.", "s"),
         ("CatBoost", "CatBoost", OI["orange"], ":", "^"),
         ("MLP", "MLP", OI["purple"], "--", "x"),
         ("Transformer", "Physics-informed transformer", OI["sky"], "-.", "+"),
         ("NWP + physics", "NWP through the physics core", "#8c564b", ":", "D"),
         ("Persistence", "Smart persistence" if h == 1 else "Day-ahead persistence", OI["grey"], "--", "*")]
    tgt = F.index + pd.Timedelta(hours=h)
    yy = pd.Series(F.y.values, index=tgt); de = yy.resample("D").sum(); nd = yy.notna().resample("D").sum(); full = nd >= 8
    for m_, *_ in M: full &= pd.Series(F[m_].values, index=tgt).notna().resample("D").sum() >= 8
    ok7 = full.astype(int).rolling(7).sum() == 7
    v = (de.rolling(7).std() / de.rolling(7).mean()).where(ok7)
    tt = tgt[F.test.values]; t0 = v[(v.index > tt[0] + pd.Timedelta(days=30)) & (v.index < tt[-1])].idxmax() - pd.Timedelta(days=6)
    sel = (tgt >= t0) & (tgt < t0 + pd.Timedelta(days=7)); x = tgt[sel]
    z = lambda a: np.nan_to_num(np.asarray(a, float)) * 100
    lo, hi = aci_band(F["Extra Trees"], F.y, h)
    fig, ax = plt.subplots(figsize=(W, 3.3))
    ax.fill_between(x, z(lo[sel]), z(hi[sel]), color=OI["blue"], alpha=.15, lw=0, label="Twin, 80% interval")
    ax.plot(x, z(F.y[sel]), color="k", lw=1.6, label="Measured", zorder=5)
    week = {}
    for m, lab, c, ls, mk in M:
        e = (F[m] - F.y)[sel].dropna(); week[m] = np.sqrt((e ** 2).mean()) * 100
        lw = 1.5 if m == "Extra Trees" else 0.8
        ax.plot(x, z(F[m][sel]), color=c, ls=ls, lw=lw, marker=mk, ms=2.6, markevery=3, zorder=6 if m == "Extra Trees" else 3,
                label=f"{lab} ({week[m]:.1f}%)")
    ax.set_ylabel("Power (% of nameplate)"); ax.set_ylim(0, 105); ax.grid(alpha=.25, lw=.4)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=F.index.tz))
    ax.set_xlabel(f"Target time (local), DKASC array {ARR}, {h}-h-ahead forecasts with NWP; in brackets: nRMSE over the week shown")
    ax.legend(frameon=False, ncol=3, fontsize=6.4, loc="upper left", bbox_to_anchor=(0, 1.30))
    fig.savefig(f"{FIG}/fig_week.pdf"); plt.close(fig)
    print("week from", t0, {k: round(v_, 1) for k, v_ in week.items()})

if "day" in which:
    # one day, 0-24 h at hourly steps, 1-h-ahead forecasts of all eight models
    import matplotlib.dates as mdates
    FC = pd.read_pickle(f"{G}/forecast_v11_nwp_pred.pkl"); TR = pd.read_pickle(f"{G}/forecast_dl11_nwp_pred.pkl")
    ARR = os.environ.get("ARR", "A4"); DAY = os.environ.get("DAY", "2025-06-01"); h = 1; OUTF = os.environ.get("OUTF", "fig_day")
    F = FC[("DKASC", ARR, h)].copy(); F["Transformer"] = TR[("DKASC", ARR, h)].reindex(F.index); F = F.asfreq("h")
    F.index = F.index + pd.Timedelta(hours=h)                     # target time
    d0 = pd.Timestamp(DAY, tz=F.index.tz); G1 = F[(F.index >= d0) & (F.index <= d0 + pd.Timedelta(hours=24))]
    M = [("Extra Trees", "Twin (Extra Trees), proposed", OI["blue"], "-", "o"),
         ("Stacked ensemble", "Stacked ensemble", OI["verm"], "--", "s"),
         ("LightGBM", "LightGBM", OI["green"], "-.", "^"),
         ("CatBoost", "CatBoost", OI["orange"], ":", "v"),
         ("MLP", "MLP", OI["purple"], "--", "x"),
         ("Transformer", "Physics-informed transformer", OI["sky"], "-.", "+"),
         ("NWP + physics", "NWP through the physics core", "#8c564b", ":", "D"),
         ("Persistence", "Smart persistence", OI["grey"], "--", "*")]
    x = (G1.index - d0) / pd.Timedelta(hours=1)
    night = G1[[m for m, *_ in M] + ["y"]].isna().all(axis=1)
    def z(a):
        a = pd.Series(np.asarray(a, float), index=G1.index); a[night] = 0.0; return a.values * 100   # night drawn as zero; daytime gaps stay gaps
    common = G1[[m for m, *_ in M] + ["y"]].dropna().index
    fig, ax = plt.subplots(figsize=(W * 0.62, 3.0))
    ax.plot(x, z(G1.y), color="k", lw=1.8, marker="o", ms=2.5, label="Measured", zorder=6)
    for m, lab, c, ls, mk in M:
        e = (G1[m] - G1.y)[common]; r = np.sqrt((e ** 2).mean()) * 100
        ax.plot(x, z(G1[m]), color=c, ls=ls, lw=1.6 if m == "Extra Trees" else 0.9, marker=mk, ms=3.2 if m == "Extra Trees" else 2.8,
                zorder=5 if m == "Extra Trees" else 3, label=f"{lab} ({r:.1f}%)")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 2)); ax.set_xlabel(f"Hour of the day (local), {d0.strftime('%d %B %Y')}, DKASC array {ARR}")
    ax.set_ylabel("Power (% of nameplate)"); ax.grid(alpha=.25, lw=.4); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=6.2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(f"{FIG}/{OUTF}.pdf"); plt.close(fig)
'''

# ====================================================================================================
# make_supp_v10.py
# ====================================================================================================
FILES['make_supp_v10.py'] = r'''
"""Builds journal/supplementary.tex (v10) from the result files."""
import os, re, json, numpy as np, pandas as pd
G = "paper_out/generic"; MY = "paper_out/multiyear"
def esc(s): return str(s).replace("_", r"\_").replace("%", r"\%")
L = [r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[margin=2.0cm]{geometry}
\usepackage{booktabs,longtable,array,amsmath,siunitx,graphicx,xurl,makecell}\usepackage[section]{placeins}\setlength{\LTcapwidth}{\textwidth}
\renewcommand{\thetable}{S\arabic{table}}\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\thesection}{S\arabic{section}}
\title{Supplementary material for\\ ``Self-tuning physics-informed digital twin for photovoltaic power prediction under sensor faults''}
\author{Anonymous Author, Anonymous Author, Anonymous Author}
\date{}
\begin{document}
\maketitle
\tableofcontents


\clearpage
\section{Settings, exclusions and cold start}"""]
# ---------------- S1 settings per system
SEL = json.load(open(f"{G}/robust_v3_selected.json")) if os.path.exists(f"{G}/robust_v3_selected.json") else {"DKASC": "?", "HKUST": "?"}
TAU = {"DKASC": 0.3, "HKUST": 0.95}; REF = {"DKASC": "previous-day NWP (live)", "HKUST": "NASA POWER (archive)"}
L.append(r"""\begin{table}[!htbp]\centering\footnotesize
\caption{Operating settings of the sensor-health layer selected on the validation period. The same settings apply to every system of a site. All systems use the global 7-day self-tuning. Brazil: no online weather (exact locations unknown), so no sensor-health layer.}\label{tab:s1}
\begin{tabular}{lllll}\toprule
Site & Systems & Reference & Recalibration & $\tau$ \\ \midrule""")
for site, n in [("DKASC", 5), ("HKUST", 33)]:
    L.append(f"{site} & {n} & {REF[site]} & {esc(SEL[site])} & {TAU[site]} \\\\")
L.append(r"BR-PVGen & 29 & -- & -- & -- \\ \bottomrule\end{tabular}\end{table}")
# ---------------- S2 exclusion manifest
M = pd.read_csv(f"{G}/exclusion_manifest.csv"); X = M[~M.included]
L.append(r"""{\footnotesize\setlength{\tabcolsep}{4pt}\setlength{\LTcapwidth}{\textwidth}\begin{longtable}{lp{4.3cm}rr>{\raggedright\arraybackslash}p{6.2cm}}
\caption{Exclusion manifest: every HKUST rooftop and BR-PVGen plant not used, with its reason. The power--GHI correlation is computed on the training period only; with this rule the set of included systems (33 and 29) is identical to the set obtained from the full record. Systems excluded only for weak correlation: S\_H\_Ho\_Sports\_Hall (0.79), PS\_015 (0.23) and PS\_029 (0.85, just below the threshold).}\label{tab:s2}\\
\toprule Site & System & \makecell[r]{Corr.\\(training)} & \makecell[r]{Training\\hours} & Reason \\ \midrule\endfirsthead
\caption[]{(continued)}\\ \toprule Site & System & \makecell[r]{Corr.\\(training)} & \makecell[r]{Training\\hours} & Reason \\ \midrule\endhead""")
for _, r in X.iterrows():
    c = "--" if not np.isfinite(r.corr_train) else f"{r.corr_train:.2f}"
    sid = esc(r.id).replace("\\_", "\\_\\allowbreak ")
    why = r.reasons.replace("corr<0.85", "correlation <0.85")
    why = re.sub(r"<([\d.]+)", lambda m: "$<" + m.group(1) + "$", esc(why)) if "<" in esc(why) else esc(why)
    hrs = int(r.hours_train) if np.isfinite(r.hours_train) else "--"
    L.append(f"{r.site} & {sid} & {c} & {hrs} & {why} \\\\")
L.append(r"\bottomrule\end{longtable}}")
# bound on the median change if the correlation-excluded systems were included
EV = pd.read_csv(f"{G}/estimation_v10.csv") if os.path.exists(f"{G}/estimation_v10.csv") else None
# ---------------- S3 cold start (unchanged numbers from the cold-start experiment)
L.append(r"""\begin{table}[!htbp]
\caption{Cold start: hourly nRMSE (\% of nameplate) by amount of local data, median [interquartile range] over systems (static models; the self-tuned cold start is in Table~\ref{tab:s4}).}
\label{tab:s3}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccc}
\toprule
Method (local data used) & Australia (5) & Hong Kong (33) & Brazil (29) \\
\midrule
\multicolumn{4}{l}{\textit{On-site GHI and temperature}}\\
Physics only (none) & 5.8 [3.7--11.9] & 12.0 [9.2--15.7] & 16.6 [15.7--18.0] \\
Physics + scale (1 week) & 4.1 [3.6--6.0] & 8.1 [6.9--9.7] & 11.6 [10.0--14.7] \\
Local hybrid (8 weeks) & 3.7 [3.7--4.3] & 8.2 [6.6--9.1] & 9.9 [8.1--13.8] \\
Transfer + fine-tuning (8 weeks) & 5.2 [5.0--6.1] & 7.8 [6.3--8.8] & 9.0 [7.8--13.3] \\
\midrule
\multicolumn{4}{l}{\textit{Online weather only: Open-Meteo / NASA POWER}}\\
Physics only (none) & 8.7 / 7.2 & 15.0 / 12.4 & -- \\
Physics + scale (1 week) & 9.1 / 6.6 & 14.4 / 12.1 & -- \\
Local hybrid (1 year) & 7.7 / 6.3 & 14.3 / 11.2 & -- \\
\bottomrule
\end{tabular}
\end{table}""")
# ---------------- S4 metadata, start month, timestamp
R = pd.read_csv(f"{G}/metadata_v10.csv"); R["case2"] = R.case.where(~R.case.str.startswith("start month"), "start month")
R["case2"] = R.case2.str.replace("nameplate", "scale error")
order = ["reference", "tilt -10 deg", "tilt +10 deg", "azimuth -10 deg", "azimuth +10 deg", "scale error -10 %", "scale error +10 %", "timestamp -30 min", "timestamp +30 min"]
lab = {"reference": "Reference (correct metadata, first week of training year)", "tilt -10 deg": r"Tilt $-10^\circ$ (fixed systems)", "tilt +10 deg": r"Tilt $+10^\circ$",
       "azimuth -10 deg": r"Azimuth $-10^\circ$", "azimuth +10 deg": r"Azimuth $+10^\circ$", "scale error -10 %": r"Scale $-10$\% (e.g.\ wrong nameplate, no first-week scale)",
       "scale error +10 %": r"Scale $+10$\%", "timestamp -30 min": r"Sun position at interval start ($-30$ min)", "timestamp +30 min": r"Sun position at interval end ($+30$ min)"}
L.append(r"""\begin{table}[!htbp]
\caption{Cold-start sensitivity without training data: physics core with the first-week scale $\lambda$, static / with hourly self-tuning started at the beginning of the test period. Median over systems of the hourly nRMSE (\% of nameplate) and the monthly energy nMAE (\% of the mean monthly energy). Tilt and azimuth rows: fixed systems only (Australia: four arrays without the tracker), so their medians are taken over a different set than the reference row; the main text uses paired differences. Most Hong Kong roofs are nearly flat, so an azimuth error has no effect there. Start month: range over the twelve possible start months of the median.}
\label{tab:s4}
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Australia (5)} & \multicolumn{2}{c}{Hong Kong (33)} & \multicolumn{2}{c}{Brazil (29)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Case & hourly & monthly & hourly & monthly & hourly & monthly \\
\midrule""")
for c in order:
    row = [lab[c]]
    for s in ["DKASC", "HKUST", "BR-PVGen"]:
        g = R[(R.case2 == c) & (R.site == s)]
        if len(g) == 0: row += ["--", "--"]; continue
        a = g[~g.self_tuning]; b = g[g.self_tuning]
        row += [f"{a.nRMSE.median():.1f} / {b.nRMSE.median():.1f}", f"{a.monthly_nMAE.median():.2f} / {b.monthly_nMAE.median():.2f}"]
    L.append(" & ".join(row) + r" \\")
row = ["Start month (12 cases), range of medians"]
for s in ["DKASC", "HKUST", "BR-PVGen"]:
    g = R[(R.case2 == "start month") & (R.site == s)]
    m1 = g[~g.self_tuning].groupby("case")[["nRMSE", "monthly_nMAE"]].median(); m2 = g[g.self_tuning].groupby("case")[["nRMSE", "monthly_nMAE"]].median()
    row += [f"{m1.nRMSE.min():.1f}--{m1.nRMSE.max():.1f} / {m2.nRMSE.min():.1f}--{m2.nRMSE.max():.1f}", f"{m1.monthly_nMAE.min():.1f}--{m1.monthly_nMAE.max():.1f} / {m2.monthly_nMAE.min():.2f}--{m2.monthly_nMAE.max():.2f}"]
L.append(" & ".join(row) + r" \\")
L.append(r"\bottomrule\end{tabular}}\end{table}")
# ---------------- S5 tau sensitivity (selection pipeline)
L.append(r"""\section{Sensor-health layer}
Table~\ref{tab:s5} gives the sensitivity to the switching threshold in the run in which $\tau$ was selected, and Table~\ref{tab:s6} the recalibration candidates on the validation and test periods.
\begin{table}[!htbp]
\caption{Sensitivity to the switching threshold $\tau$ in the selection run (clean-trained static ensemble, NASA POWER reference, before self-tuning was added to every model): median hourly nRMSE (\%) on the test period (Australia / Hong Kong). Soft: $w_t\hat y^{\mathrm{clean}}_t+(1-w_t)\hat y^{\mathrm{robust}}_t$. $^\dagger$Selected on validation and kept fixed in all later runs.}
\label{tab:s5}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Rule & Clean & 10 dB & 5 dB & 2 dB \\
\midrule
$\tau=0.3$$^\dagger$ (AU) & 1.7 / 5.4 & 6.4 / 10.4 & 6.3 / 10.0 & 6.4 / 9.6 \\
$\tau=0.5$ & 1.9 / 5.4 & 5.8 / 10.4 & 6.3 / 9.2 & 6.4 / 9.6 \\
$\tau=0.7$ & 1.9 / 5.4 & 5.8 / 10.0 & 6.3 / 9.2 & 6.4 / 9.6 \\
$\tau=0.9$ & 2.3 / 5.4 & 5.8 / 9.1 & 6.3 / 9.2 & 6.4 / 9.6 \\
$\tau=0.95$$^\dagger$ (HK) & 2.3 / 5.4 & 5.8 / 9.1 & 6.3 / 9.2 & 6.4 / 9.6 \\
Soft blend & 1.9 / 5.4 & 5.8 / 9.8 & 6.3 / 9.4 & 6.4 / 9.6 \\
\bottomrule
\end{tabular}
\end{table}""")
# ---------------- S6 recalibration candidates (robust_v3)
if os.path.exists(f"{G}/robust_v3.csv"):
    r = pd.read_csv(f"{G}/robust_v3.csv"); r = r[~r.model.str.contains("share")]
    KS = ["none", "bias -15%", "bias +10%", "drift +1%/month", "spikes", "stuck", "missing", "soiling", "shading"]
    KL = ["None", r"$-15$\%", r"$+10$\%", "Drift", "Spikes", "Frozen", "Gaps", "Soiling", "Shading"]
    L.append(r"""\begin{table}[!htbp]
\caption{Recalibration candidates (full twin with self-tuning): median hourly nRMSE (\%) on the validation period (last eight weeks of the training year, faults injected there; used for the selection) and on the test period. Persist: rescaling starts after 5 days outside the band and stops after 5 days within half the band. $^\dagger$Selected (lowest mean validation error) for the live reference.}
\label{tab:s6}
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llll""" + "c" * len(KS) + r"""}
\toprule
Site & Reference & Period & Candidate & """ + " & ".join(KL) + r""" \\
\midrule""")
    for (site, ref) in [("DKASC", "NWP (live)"), ("DKASC", "NASA POWER"), ("HKUST", "NASA POWER")]:
        for stage in ["val", "test"]:
            d = r[(r.site == site) & (r.ref == ref) & (r.stage == stage) & r.model.str.startswith("Twin [")]
            for cand in ["repair only", "plain 5%/14 d", "persist 5%/14 d", "persist 5%/28 d"]:
                g = d[d.model == f"Twin [{cand}]"].groupby("cond").nRMSE.median().reindex(KS)
                mark = r"$^\dagger$" if SEL.get(site) == cand and (site == "HKUST" or ref.startswith("NWP")) else ""
                L.append(f"{'Australia' if site == 'DKASC' else 'Hong Kong'} & {ref} & {'validation' if stage == 'val' else 'test'} & {esc(cand)}{mark} & " + " & ".join("--" if not np.isfinite(v) else f"{v:.2f}" for v in g.values) + r" \\")
            L.append(r"\midrule")
    L[-1] = r"\bottomrule\end{tabular}\end{table}"
# ---------------- S7 eta sensitivity (intervals_v10)
if os.path.exists(f"{G}/intervals_v10.csv"):
    I = pd.read_csv(f"{G}/intervals_v10.csv")
    L.append(r"""\section{Prediction intervals and model choice}
Table~\ref{tab:s7} gives the sensitivity of the adaptive conformal update to its step size, and Table~\ref{tab:s12} the model choice without self-tuning.
\begin{table}[!htbp]\centering\footnotesize
\caption{Sensitivity of the adaptive conformal update to its step size $\eta$ (80\% intervals): median coverage, width and Winkler score (\% of nameplate) over systems on the test periods. The paper uses $\eta=0.005$.}\label{tab:s7}
\begin{tabular}{lccccccccc}\toprule
 & \multicolumn{3}{c}{Australia (5)} & \multicolumn{3}{c}{Hong Kong (33)} & \multicolumn{3}{c}{Brazil (29)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
$\eta$ & cov. & width & score & cov. & width & score & cov. & width & score \\ \midrule""")
    for eta in ["0.001", "0.002", "0.005", "0.01", "0.02"]:
        meth = "ACI" if eta == "0.005" else f"ACI eta={eta}"
        g = I[(I.method == meth) & (I.level == 0.8)].groupby("site")[["coverage", "width", "winkler"]].median()
        L.append(eta + " & " + " & ".join(f"{g.loc[s].coverage:.3f} & {g.loc[s].width:.1f} & {g.loc[s].winkler:.1f}" for s in ["DKASC", "HKUST", "BR-PVGen"]) + r" \\")
    L.append(r"\bottomrule\end{tabular}\end{table}")
# ---------------- static model choice
if os.path.exists("journal/tab_s12.tex"): L.append(open("journal/tab_s12.tex").read())
# ---------------- S8 degradation (demonstration + synthetic validation)
P = pd.read_csv(f"{MY}/plr_synthetic_v10.csv"); P["bias"] = P.est - P.injected
S = P.groupby("injected").agg(bias=("bias", "median"), mae=("bias", lambda v: np.median(np.abs(v))), cov=("covered", "mean"), width=("hi", "median"))
L.append(r"""\section{Degradation and remaining useful life}
The degradation layer can be assessed only where a multi-year record exists, i.e.\ at DKASC. The on-site pyranometer drifted upward by 0.3--0.5\% per year against NASA POWER, Open-Meteo and the clear-sky model on clear days, so a performance loss rate (PLR) computed from it overstates the loss by about this amount; the twin's index therefore uses online weather. Table~\ref{tab:s8} and Fig.~\ref{fig:s1} show the long-term health of the four fixed arrays over 2015--2025 (the tracker A1 lost sub-arrays during this period). The state of health (SOH) assumes that the loss rate measured since 2015 also held since installation; RUL is the time to 80\% of the initial performance and is declared only if at least 95\% of the bootstrap samples show a loss. With ten years of data and loss rates below 1\%/year, the PLR uncertainty dominates, so the RUL mainly separates arrays that are clearly ageing (A4) from those whose loss is not yet measurable (A5).

\textit{Validation on injected losses.} The estimator was validated on semi-synthetic series: for each array, the real daily index (with its real gaps, noise and seasonality) was detrended by its own PLR, the years were permuted (matched by day of year), a known PLR was injected, and the series was analysed exactly as above (100 replicates per array and injected rate). Table~\ref{tab:s9} shows that the median PLR is unbiased to within 0.06 points per year and that the 95\% block-bootstrap interval covers the injected rate in 97--99\% of the replicates, i.e.\ it is slightly conservative.""")
L.append(r"""\begin{table}[!htbp]
\caption{Demonstration of the degradation layer on the four fixed DKASC arrays (single site), 2015--2025: sensor-free PLR (median and 95\% interval), state of health in mid-2025 and remaining useful life to 80\% (median and P10--P90 range).}
\label{tab:s8}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lllccc}
\toprule
Array & Technology & Installed & PLR (\%/year) & SOH (\%) & RUL (years) \\
\midrule
A2 & a-Si & 2008 & $-0.60$ [$-1.20$, $+0.05$] & 89 & 16 [4--63] \\
A3 & CdTe & 2010 & $-0.47$ [$-0.87$, $-0.07$] & 93 & 27 [12--83] \\
A4 & poly-Si & 2012 & $-0.75$ [$-1.16$, $-0.38$] & 90 & 13 [6--27] \\
A5 & poly-Si & 2016 & $-0.26$ [$-0.76$, $+0.13$] & 98 & loss not significant \\
\bottomrule
\end{tabular}
\end{table}""")
L.append(r"""\begin{table}[!htbp]
\caption{Validation of the PLR estimator on injected losses (four arrays, 100 replicates each): median bias and median absolute error of the estimated PLR (percentage points per year), and coverage of the 95\% block-bootstrap interval.}
\label{tab:s9}
\centering\footnotesize
\begin{tabular}{lccc}
\toprule
Injected PLR (\%/year) & Bias & Median abs.\ error & Coverage of 95\% interval \\
\midrule""")
for inj, r_ in S.sort_index(ascending=False).iterrows():
    L.append(f"${inj:+.2f}$ & ${r_.bias:+.3f}$ & {r_.mae:.3f} & {r_['cov']:.2f} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
L.append(r"""\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{figures/fig_longterm.pdf}
\caption{Long-term health of the DKASC arrays. (a) Quarterly performance index; (b) drift of the on-site pyranometer against three references; (c) year-on-year PLR from on-site and online weather; (d) state of health from the sensor-free PLR with the 80\% end-of-life threshold.}\label{fig:s1}\end{figure}""")
# ---------------- S9 Pakistan semi-synthetic + figure
Q = pd.read_csv("paper_out/pakistan/semisynthetic_realistic.csv")
L.append(r"""\section{Online weather and a semi-synthetic test in Pakistan}
No measured PV power from Pakistan was used. Fig.~\ref{fig:s2} shows the seasonal bias of online GHI against the nine ESMAP ground stations and the resulting bias of the annual yield. As an illustration only, the ``measured'' power of a 1~kWp array at each station was simulated from the ground irradiance and temperature with a reference model that deliberately differs from the twin's physics core (Perez transposition, Faiman cell temperature, a temperature coefficient of $-0.40$\%/K, 10\% losses, soiling that accumulates by 0.15\%/day, 0.3\%/day in the dusty winter months, with cleaning every 30 days, clipping at a DC/AC ratio of 1.25 and 1\% measurement noise); the twin saw only NASA POWER weather and this power (Table~\ref{tab:s10}). Because the simulated losses are multiplicative and slow, they are of the kind that a scalar self-tuning factor absorbs, so this test illustrates the mechanism and is not evidence of accuracy on real Pakistani systems; the main text instead compares the online-weather error at the stations with that at the PV sites, where the twin was evaluated on measured power.""")
L.append(r"""The accuracy of a twin without an on-site sensor is bounded by the error of its online irradiance. Table~\ref{tab:sghi} compares the daily GHI error of NASA POWER and Open-Meteo at the two PV sites, where the sensor-free twin was evaluated on measured power (main text, Section~5.4), with the same error at the nine ESMAP ground stations. At the PV sites the daily error is 9.5--11.4\% (Australia) and 28.7--32.7\% (Hong Kong, urban and cloudy); at the Pakistani stations it is 5.2--13.0\% for NASA POWER at eight of nine stations (20.9\% in Peshawar) and 8.3--20.9\% for Open-Meteo, below the error at the Hong Kong PV site. In the north, Open-Meteo overestimates winter (December--February) GHI by 15--26\% and NASA POWER by up to 19\% (Fig.~\ref{fig:s2}); the cause, possibly winter haze, was not analysed. This bias is multiplicative and slowly varying, the kind that the first-week scale and self-tuning removed on the measured systems. None of this replaces a test on measured Pakistani PV power, which remains future work.""")
L.append(open("journal/tab_sghi_supp.tex").read())
L.append(r"""\begin{table}[!htbp]
\caption{Semi-synthetic test at the nine ESMAP stations (simulated power, NASA POWER weather): monthly energy nMAE (\%) of the physics core, with the first-week scale, and with hourly self-tuning; hourly nMAE (\% of nameplate) of the self-tuned twin.}
\label{tab:s10}
\centering\footnotesize
\begin{tabular}{lcccc}
\toprule
Station & Physics core & + first-week scale & + self-tuning & Hourly nMAE (self-tuned) \\
\midrule""")
for st in ["Peshawar", "Islamabad", "Lahore", "Multan", "Bahawalpur", "Quetta", "Khuzdar", "Hyderabad", "Karachi"]:
    g = Q[Q.station == st].set_index("variant")
    if len(g) == 0: continue
    L.append(f"{st} & {g.monthly_nMAE.iloc[0]:.2f} & {g.monthly_nMAE.iloc[1]:.2f} & {g.monthly_nMAE.iloc[2]:.2f} & {g.nMAE.iloc[2]:.1f} \\\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
L.append(r"""\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{figures/fig_pakistan.pdf}
\caption{Online weather against the nine ground stations in Pakistan: (a) seasonal bias of online GHI (bars: Open-Meteo; diamonds: NASA POWER); (b) bias of the annual PV yield that a model driven by online weather would predict.}\label{fig:s2}\end{figure}""")
# ---------------- S10 dashboard
L.append(r"""\section{Power alerts}""")
L.append(open("journal/tab_alerts.tex").read().replace(r"\begin{table}[!t]", r"\begin{table}[!htbp]"))
L.append(r"""\section{The digital twin in operation}
The twin runs as a web application that replays the measured data of each site hour by hour and shows, at every hour, only what the twin could have known at that time (Fig.~\ref{fig:s3}): the measured power and the prediction with its 80\% interval, the forecasts for +1, +6 and +24~h and the day-ahead curve, the state of the pyranometer (healthy, recalibrated, or replaced by online weather), its weight in the fusion and the model in use, the self-tuning factor, the PLR and SOH, and an event log. In the replay shown, the pyranometer of array A4 under-reads by 15\% from 7 February 2025 and freezes on 15 February; the twin recalibrates it and replaces the frozen readings, and power alerts are suppressed while the sensor is replaced, so that a sensor fault is not reported as a system fault.
\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{figures/fig_dt.png}
\caption{Web dashboard of the digital twin replaying Alice Springs (array A4) at 13:00 on 17 February 2025 with an injected pyranometer fault ($-15$\% offset from 7 February, frozen readings on 15 February).}\label{fig:s3}\end{figure}""")
# ---------------- S11 statistics
if os.path.exists(f"{G}/stats_v10.csv"):
    T = pd.read_csv(f"{G}/stats_v10.csv")
    L.append(r"""\section{Statistical tests}
\begin{longtable}{>{\raggedright\arraybackslash}p{7.2cm}lrrr}
\caption{Paired Wilcoxon signed-rank tests over systems behind the main-text comparisons, with Holm correction within each family; $n$: systems; better: systems on which the first configuration has the lower error. --: not computed for the five Australian arrays, too few for the test. Systems at one site share their weather, so these $p$-values are secondary to the day-block bootstrap intervals.}\label{tab:s11}\\
\toprule Comparison & Family & $n$ (better) & $p$ & $p_{\mathrm{Holm}}$ \\ \midrule\endfirsthead
\caption[]{(continued)}\\ \toprule Comparison & Family & $n$ (better) & $p$ & $p_{\mathrm{Holm}}$ \\ \midrule\endhead""")
    SITE = {"DKASC": "Australia", "HKUST": "Hong Kong", "BR-PVGen": "Brazil"}
    COND = {"none": "healthy sensor", "bias -15%": "$-15$\\% offset", "bias +10%": "$+10$\\% offset", "drift +1%/month": "drift", "spikes": "spikes",
            "stuck": "frozen readings", "missing": "gaps", "soiling": "soiling", "shading": "sensor shading", "cosine": "cosine error",
            "time shift": "clock 1 h late", "dropouts": "dropouts", "10 dB": "noise 10 dB", "5 dB": "noise 5 dB", "2 dB": "noise 2 dB", "2 dB AR": "noise 2 dB, correlated"}
    FAM = {"RQ1 self-tuning": "RQ1 self-tuning", "RQ1 model choice": "RQ1 model choice", "RQ3 DKASC": "RQ3 Australia", "RQ3 HKUST": "RQ3 Hong Kong", "Deep learning": "RQ1 deep learning"}
    def fmtp(v):
        return "--" if pd.isna(v) else f"{v:.2g}"
    def label(c):
        parts = [x.strip() for x in c.split(",")]
        site = SITE.get(parts[-1], None)
        if c.startswith("self-tuned vs static"):
            return f"Self-tuned vs static Extra Trees, {'hourly nRMSE' if parts[1] == 'nRMSE' else 'monthly nMAE'}, {site}"
        if c.startswith("Extra Trees vs stacked"):
            return f"Extra Trees vs stacked ensemble (self-tuned), {'validation' if parts[1].startswith('val') else 'test'} nRMSE, {site}"
        if c.startswith("twin vs"):
            other = "raw sensor (self-tuned)" if parts[0].endswith("Stacked") else "LightGBM + online features (NI)"
            cond = parts[2] if parts[0].endswith("Stacked") else parts[1]
            return f"Full twin vs {other}, {COND.get(cond, cond)}, {site}"
        if c.startswith("static Extra Trees vs"):
            m = c.replace("static Extra Trees vs ", "").replace(" (clean)", "").replace("Hybrid-Transformer", "physics-informed transformer")
            return f"Static Extra Trees vs {m}, clean data (25 systems)"
        return esc(c)
    for _, r_ in T.iterrows():
        L.append(f"{label(r_.comparison)} & {FAM.get(r_.family, esc(r_.family))} & {int(r_.n)} ({int(r_.better)}) & {fmtp(r_.p)} & {fmtp(r_.p_holm)} \\\\")
    L.append(r"\bottomrule\end{longtable}")
L.append(r"""\section{Settings of the twin and the baselines}""")
L.append(open("journal/tab_hyper_supp.tex").read())
L.append(r"""\section{Code and data}
The experiment scripts (one per table and figure), the causality test (\texttt{test\_no\_lookahead.py}: every online component gives identical output at hour $t$ on the full record and on the record truncated at $t$), the split and exclusion manifests and the web twin are provided with the submission.
\end{document}""")
open("journal/supplementary.tex", "w").write("\n".join(L)); print("supplement written", len(L))
'''

# ====================================================================================================
# pvtwin/alerts_v10.py
# ====================================================================================================
FILES['pvtwin/alerts_v10.py'] = r'''
"""evaluation of the twin's power alerts, on all 67 systems.
Alert rule: trailing 3-day ratio = measured daylight energy / energy expected by the FROZEN model (the static learner,
not self-tuned); threshold = 2.5th percentile of this ratio on the validation quarter of the training year (out-of-sample
predictions); an alert is active while the ratio is below the threshold. (A first rule - daily ratio below its 10th
percentile on two consecutive days - gave 4-8 false alarm days per month and was replaced.)
False alarms are counted as alert episodes (onsets) per month.
Injected power faults in the test period (measured power multiplied, model inputs unchanged):
  steps of -10, -20, -30, -50 % from an onset day to the end; ramps reaching -10..-50 % linearly over 30 days.
Onsets: 6 per system (spread over the test period, at least 30 days before its end).
Scores: detection rate within 30 days, median detection delay (days), false alarms per month on the unfaulted test
period. The same rule on the SELF-TUNED prediction shows why the twin keeps a frozen copy for alerts."""
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = pd.read_pickle("paper_out/generic/estimation_v10_pred.pkl")
def daily(D, col, fac=None):
    y = D.y if fac is None else D.y * fac
    m = D[col].notna() & y.notna() & (D[col] > 0.02)
    g = pd.DataFrame({"y": y[m], "p": D[col][m]}).groupby(D.index[m].normalize()); n = g.size(); s = g.sum()[n >= 4]
    s = s.asfreq("D"); r3 = s.y.rolling(3, min_periods=2).sum() / s.p.rolling(3, min_periods=2).sum()
    return r3.where(s.p.rolling(3, min_periods=2).sum() > 0.15).dropna()
def ratio3(rho_num_den):
    return rho_num_den
def alerts(rho, thr):
    return rho < thr
rows = []; rng = np.random.default_rng(5)
for key, D in P.items():
    D = D.copy(); tr = D.train.astype(bool); te = D.test.astype(bool)
    D["frozen"] = D.static.where(te, D.oof)                     # frozen model: OOF in training year, static in test
    rho_tr = daily(D[tr & D.oof.notna()], "frozen"); thr = float(rho_tr.quantile(0.025))
    T = D[te]; days = pd.Index(T.index.normalize().unique())
    if len(days) < 90: continue
    for col, lab in [("frozen", "frozen model"), ("main", "self-tuned model")]:
        rho0 = daily(T, col); fa = alerts(rho0, thr)
        months = len(rho0) / 30.4
        rows.append(dict(site=key[0], system=key[1], model=lab, fault="none", size=0, onset=None, detected=np.nan, delay=np.nan,
                         false_per_month=float((fa & ~fa.shift(1, fill_value=False)).sum() / months) if months > 0 else np.nan))
        for j, oi in enumerate(np.linspace(10, len(days) - 31, 6).astype(int)):
            onset = days[oi]
            for kind in ("step", "ramp"):
                for size in (0.1, 0.2, 0.3, 0.5):
                    dd = (T.index.normalize() - onset).days.values.astype(float)
                    fac = np.where(dd < 0, 1.0, 1 - size) if kind == "step" else np.where(dd < 0, 1.0, 1 - size * np.clip(dd / 30, 0, 1))
                    fac = pd.Series(fac, index=T.index)
                    if col == "main":
                        # the self-tuning sees the faulty measured power: recompute the factor on the faulty series
                        hist = D[tr]; s_ = pd.concat([hist.oof, T.static]).sort_index(); yy = pd.concat([hist.y, T.y * fac]).sort_index()
                        use = (s_ > 0.1) & yy.notna()
                        num = yy.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = s_.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
                        Tx = T.copy(); Tx["main"] = (s_ * (num / den).clip(0.7, 1.3).fillna(1.0)).reindex(T.index)
                    else: Tx = T
                    rho = daily(Tx, col, fac); a = alerts(rho, thr)
                    post = a[(a.index >= onset) & (a.index < onset + pd.Timedelta(days=30))]
                    hit = post[post]; det = len(hit) > 0
                    rows.append(dict(site=key[0], system=key[1], model=lab, fault=kind, size=size, onset=str(onset.date()), detected=float(det),
                                     delay=float((hit.index[0] - onset).days) if det else np.nan, false_per_month=np.nan))
    print(key, flush=True)
R = pd.DataFrame(rows); R.to_csv("paper_out/generic/alerts_v10.csv", index=False); pd.set_option("display.width", 200)
print(R[R.fault == "none"].groupby(["model", "site"]).false_per_month.median().round(2))
print(R[R.fault != "none"].groupby(["model", "fault", "size", "site"])[["detected", "delay"]].agg({"detected": "mean", "delay": "median"}).round(2).to_string())
'''

# ====================================================================================================
# pvtwin/backtest_dkasc.py
# ====================================================================================================
FILES['pvtwin/backtest_dkasc.py'] = r'''
"""Multi-year rolling-origin backtest of the main model at DKASC.
For every fixed array (A2-A5) and every pair of consecutive years with data (2015->2016, ..., 2021->2022, 2024->2025;
2023 is missing), the stacked ensemble is trained on year Y and tested on year Y+1, with the self-tuning variant
selected on the last 8 weeks of year Y exactly as in estimation_final.py. Inputs: on-site GHI and air temperature."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "estimation_final.py")).read()
exec(src.split("rows = []; PRED = {}")[0])                       # models, tuners, error helpers, SYS (for the Site objects)
D = "data/dkasc_all"; TZ = "Australia/Darwin"; WS = "101_DKA_WeatherStation_"
ARR = {"A2": "93_DKA_M4_A_Phase_Active_Power", "A3": "61_DKA_M15_A_Phase_Active_Power", "A4": "63_DKA_M17_A_Phase_Active_Power", "A5": "213_DKA_M16_A_Phase_II_Active_Power"}
cols = ["timestamp", WS + "Global_Horizontal_Radiation", WS + "Weather_Temperature_Celsius"] + list(ARR.values())
CACHE = "paper_out/multiyear/dkasc_hourly_2015_2025.pkl"
if os.path.exists(CACHE): H = pd.read_pickle(CACHE)
else:
    parts = []
    for yr in [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025]:
        d = pd.read_csv(f"{D}/Alice_Springs_{yr}.csv", usecols=cols, dtype=str)
        d["timestamp"] = pd.to_datetime(d.timestamp, errors="coerce").dt.round("5min")
        for c in cols[1:]: d[c] = pd.to_numeric(d[c], errors="coerce")
        parts.append(d[d.timestamp.dt.year == yr]); print(yr, len(parts[-1]), flush=True)
    df = pd.concat(parts).groupby("timestamp").mean().sort_index(); df.index = df.index.tz_localize(TZ)
    g = df[WS + "Global_Horizontal_Radiation"].where(df[WS + "Global_Horizontal_Radiation"].between(0, 1400)); t = df[WS + "Weather_Temperature_Celsius"].where(df[WS + "Weather_Temperature_Celsius"].between(-10, 55))
    X = pd.DataFrame({"ghi": g, "temp": t})
    for a, c in ARR.items(): X[a] = df[c]
    cnt = X.resample("1h").count(); H = X.resample("1h").mean().where(cnt >= 10)   # hourly mean, at least 10 of 12 values
    H.to_pickle(CACHE)
print("hourly", H.shape, H.index.min(), H.index.max(), flush=True)
PAIRS = [(y, y + 1) for y in range(2015, 2022)] + [(2024, 2025)]
rows = []; t0 = time.time()
for a in ARR:
    site = SYS[("DKASC", a)]["sites"][0]; kwp = site.kwp
    W = H[["ghi", "temp"]].copy(); W = W.asfreq("h")
    y = (H[a].reindex(W.index) / kwp).clip(lower=0)
    y = y.where(~((W.ghi > 300) & (y < 0.02)))                                         # whole-array outages
    stuck = (y.diff().abs() < 1e-9) & (y > 0.02); y = y.where(~stuck)                  # frozen logger values
    F_all = addcal(feats(W, [site]))
    for (ytr, yte) in PAIRS:
        trp, tep = (f"{ytr}-01-01", f"{ytr}-12-31"), (f"{yte}-01-01", f"{yte}-12-31")
        F = F_all.copy(); tr = mask(F, y, trp); te = mask(F, y, tep); allok = mask(F, y, (trp[0], tep[1]))
        if tr.sum() < 2000 or te.sum() < 2000: print(a, ytr, "skip", int(tr.sum()), int(te.sum())); continue
        if F.index[tr].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0
        idx_tr = np.where(tr)[0]; oof = {m: np.full(len(F), np.nan) for m in MODELS}
        for f in np.array_split(idx_tr, 4):
            trf = tr.copy(); trf[f] = False
            for m, (k, c, mk) in MODELS.items(): oof[m][f] = np.clip(fitpred(k, c, mk, F[trf], y[trf], F.iloc[f]), 0, 1.2)
        A = np.column_stack([oof[m][idx_tr] for m in MODELS]); yv = y.values[idx_tr].astype(float); ok = np.isfinite(A).all(1) & np.isfinite(yv)
        w, _ = nnls(A[ok], yv[ok]); w = w / w.sum() if w.sum() > 0 else np.ones(len(MODELS)) / len(MODELS)
        p_oof = pd.Series(np.nan, index=F.index); p_oof[tr] = A @ w; pt = pd.Series(np.nan, index=F.index)
        for wi, (m, (k, c, mk)) in zip(w, MODELS.items()):
            if wi <= 0: continue
            pt[allok] = np.nan_to_num(pt[allok]) + wi * np.clip(fitpred(k, c, mk, F[tr], y[tr], F[allok]), 0, 1.2)
        pt = pt.clip(0, 1.2); tz = F.index.tz; tr_end = pd.Timestamp(trp[1], tz=tz) + pd.Timedelta(days=1)
        val = pd.Series(tr & (F.index >= tr_end - pd.Timedelta(days=56)), index=F.index); vtr = pd.Series(tr, index=F.index)
        sc = {n: err(f(p_oof, y, vtr)[val], y[val])[0] for n, f in TUNERS.items()}; best = min(sc, key=sc.get)
        hist = p_oof.where(tr, pt); main = TUNERS[best](hist, y, pd.Series(allok, index=F.index))
        for n, p in {"static stacked": pt, "twin (self-tuned)": main}.items():
            r_h, a_h = err(p[te], y[te]); r_d, a_d = agg_err(p[te], y[te], "D"); r_m, a_m = agg_err(p[te], y[te], "M")
            rows.append(dict(array=a, train=ytr, test=yte, model=n, tuner=best, nRMSE=r_h, nMAE=a_h, daily_nMAE=a_d, monthly_nMAE=a_m, hours=int(te.sum())))
        print(a, ytr, yte, best, round(rows[-1]["nRMSE"], 2), round(rows[-1]["monthly_nMAE"], 2), round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv("paper_out/multiyear/backtest_dkasc.csv", index=False)
R = pd.DataFrame(rows); R.to_csv("paper_out/multiyear/backtest_dkasc.csv", index=False); pd.set_option("display.width", 200)
print(R.pivot_table(index=["array", "test"], columns="model", values=["nRMSE", "monthly_nMAE"]).round(2).to_string())
print(R.groupby("model")[["nRMSE", "nMAE", "daily_nMAE", "monthly_nMAE"]].describe().round(2).T.to_string()); print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/backtest_v10.py
# ====================================================================================================
FILES['pvtwin/backtest_v10.py'] = r'''
"""multi-year DKASC backtest.
One pipeline and one self-tuning rule (global 7-day factor) for every configuration, so the rolling backtest and the
real-fault table come from the same code:
  physics + first-week scale | stacked (static) | stacked, self-tuned, raw sensor | full twin (sensor-health layer with
  the setting selected for Australia on validation, switching at tau = 0.3, self-tuned).
Pairs: train Y, test Y+1 for 2015..2022 and 2024->2025 (fixed arrays A2-A5; A1 lost sub-arrays before 2024), and the
LOCKED confirmatory pair 2025 -> 1 Jan..11 Feb 2026 for all five arrays (design frozen before these data were used).
Reference for the layer: previous-day NWP run (live) where the archive exists (2024 on), otherwise the archive product
(NASA POWER or Open-Meteo, whichever agrees better with the sensor in the training year)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src3 = open(os.path.join(HERE, "robust_v3.py")).read(); exec(src3.split("OUTR = ")[0])
if os.environ.get("MAIN") == "et":
    # main learner selected on the forward-chained validation fold: physics-residual Extra Trees (single learner)
    MODELS = {"Hybrid + time (Extra Trees)": MODELS["Hybrid + time (Extra Trees)"]}
    def stack_fit(F, y, tr): return np.array([1.0])
CAND = os.environ.get("CAND", "persist 5%/28 d"); CC = {c[0]: c for c in CANDS}[CAND]
U = "data/raw"; TZ = "Australia/Darwin"; WS = "101_DKA_WeatherStation_"
def om_read(p):
    d = pd.read_csv(p, skiprows=3)
    return pd.DataFrame({"ghi": d.iloc[:, 1].values, "temp": d.iloc[:, 3].values}, index=pd.to_datetime(d.time).dt.tz_localize("UTC")).tz_convert(TZ)
def na_read(p):
    L = open(p).readlines(); k_ = [j for j, l in enumerate(L) if l.startswith("YEAR")][0]; n = pd.read_csv(p, skiprows=k_)
    return pd.DataFrame({"ghi": n.ALLSKY_SFC_SW_DWN.values, "temp": n.T2M.values}, index=pd.to_datetime(dict(year=n.YEAR, month=n.MO, day=n.DY, hour=n.HR)).dt.tz_localize("UTC")).replace(-999, np.nan).tz_convert(TZ)
def shift(o, m): o = o.copy(); o.index = o.index + pd.Timedelta(minutes=m); return o
# 2015-2022: the station cache H holds means over LOCAL hours (Darwin, UTC+9:30) stamped at the interval start; it is
# re-stamped at the interval midpoint (+30 min) so that the sun position is computed at mid-interval, and the archive
# weather keeps the relative alignment found by maximum correlation (Open-Meteo -30 min, NASA POWER +30 min) plus 30 min.
om = shift(om_read(f"{U}/open-meteo-23.80S133.86E558m_2.csv"), 0)
na = pd.concat([shift(na_read(f"{U}/POWER_Point_Hourly_20150101_20191231_023d76S_133d88E_UTC.csv"), 60),
                shift(na_read(f"{U}/POWER_Point_Hourly_20200101_20231231_023d76S_133d88E_UTC.csv"), 60)])
om = om[~om.index.duplicated()].sort_index(); na = na[~na.index.duplicated()].sort_index()
# hourly station data: 2015-2025 cache (A2-A5) and a 2024-2026 cache with all five arrays
H = pd.read_pickle("paper_out/multiyear/dkasc_hourly_2015_2025.pkl"); H.index = H.index + pd.Timedelta(minutes=30)
ARR5 = {"A1": "78_DKA_M11_3_Phase_Active_Power", "A2": "93_DKA_M4_A_Phase_Active_Power", "A3": "61_DKA_M15_A_Phase_Active_Power",
        "A4": "63_DKA_M17_A_Phase_Active_Power", "A5": "213_DKA_M16_A_Phase_II_Active_Power"}
C26 = "paper_out/multiyear/dkasc_hourly_2024_2026.pkl"
if os.path.exists(C26): H26 = pd.read_pickle(C26)
else:
    cols = ["timestamp", WS + "Global_Horizontal_Radiation", WS + "Weather_Temperature_Celsius"] + list(ARR5.values()); parts = []
    for yr in (2024, 2025, 2026):
        dd = pd.read_csv(f"data/dkasc26/Alice_Springs_{yr}.csv", usecols=lambda c: c in cols, dtype=str)
        dd["timestamp"] = pd.to_datetime(dd.timestamp, errors="coerce").dt.round("5min")
        for c in dd.columns[1:]: dd[c] = pd.to_numeric(dd[c], errors="coerce")
        parts.append(dd[dd.timestamp.dt.year == yr])
    df_ = pd.concat(parts).groupby("timestamp").mean().sort_index(); df_.index = df_.index.tz_localize(TZ)
    g = df_[WS + "Global_Horizontal_Radiation"].where(df_[WS + "Global_Horizontal_Radiation"].between(0, 1400))
    t = df_[WS + "Weather_Temperature_Celsius"].where(df_[WS + "Weather_Temperature_Celsius"].between(-10, 55))
    X = pd.DataFrame({"ghi": g, "temp": t})
    for a, c in ARR5.items(): X[a] = df_[c] if c in df_ else np.nan
    # hourly means over UTC hour boundaries, stamped at mid-interval (same convention as the main experiments)
    u = X.tz_convert("UTC"); cnt = u.resample("1h").count(); Hh = u.resample("1h").mean().where(cnt >= 10)
    Hh.index = (Hh.index + pd.Timedelta(minutes=30)).tz_convert(TZ); H26 = Hh; H26.to_pickle(C26)
nwp = _read_om(NWP_FILES["bm"], TZ)
PAIRS = [(y_, y_ + 1) for y_ in range(2015, 2022)] + [(2024, 2025), (2025, 2026)]
TAG = os.environ.get("TAG", ""); OUTB = f"paper_out/multiyear/backtest_v10{TAG}.csv"; OUTP = f"paper_out/multiyear/backtest_v10{TAG}_pred.pkl"
rows = []; PRED = {}; t0 = time.time()
def first_week_scale(F, y, tr):
    idx = F.index[tr]; wk = (F.index >= idx[0]) & (F.index < idx[0] + pd.Timedelta(days=7))
    s = wk & (F.kt > 0.5).values & (F.zenith < 70).values & (F.y_phys > 0.1).values & y.notna().values
    return float((y[s] / F.y_phys[s]).median()) if s.sum() >= 5 else 1.0
for a in os.environ.get("ARRS", "A2,A3,A4,A5,A1").split(","):
    site = SYS[("DKASC", a)]["sites"][0]
    for (ytr, yte) in PAIRS:
        if a == "A1" and ytr < 2025: continue
        HH = H26 if ytr >= 2024 else H
        if a not in HH: continue
        W = HH[["ghi", "temp"]].asfreq("h"); W["wind"] = np.nan
        y = (HH[a].reindex(W.index) / site.kwp).clip(lower=0); y = y.where(~((W.ghi > 300) & (y < 0.02))); y = y.where(~((y.diff().abs() < 1e-9) & (y > 0.02)))
        trp = (f"{ytr}-01-01", f"{ytr}-12-31"); tep = (f"{yte}-01-01", f"{yte}-12-31" if yte < 2026 else "2026-02-11")
        F0 = addcal(feats(W, [site])); tr = mask(F0, y, trp); te = mask(F0, y, tep)
        if tr.sum() < 2000 or te.sum() < 300: continue
        if F0.index[tr].dayofyear.nunique() < 330: F0[["ds", "dc"]] = 0.0
        cal = F0[["ds", "dc"]]
        if ytr >= 2024:
            nw = nwp.reindex(W.index); Wo = pd.DataFrame({"ghi": nw["shortwave_radiation_previous_day1"], "temp": nw["temperature_2m_previous_day1"], "wind": np.nan}, index=W.index)
            refname = "NWP (live)"; ref = learn_ref(W, Wo, tr)
        else:
            best = None
            for nm, o in [("Open-Meteo", om), ("NASA POWER", na)]:
                Wo_ = o.reindex(W.index); Wo_["wind"] = np.nan; ref_ = learn_ref(W, Wo_, tr); sel = tr & W.ghi.notna().values & (W.ghi > 20).values
                rel = ref_["ghi"][2] / float(np.mean(W.ghi[sel] ** 2))
                if best is None or rel < best[3]: best = (nm, Wo_, ref_, rel)
            refname, Wo, ref, _ = best
        r0 = ref["ghi"][0]; FE = lambda Wx: with_online(feats(Wx, [site]).join(cal), Wo)
        Fc = with_online(F0, Wo); idx = F0.index[te]; yev = y[te]; hist_idx = F0.index[tr]
        wst = stack_fit(Fc, y, tr); Mc = members(Fc[tr], y[tr], wst)
        day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
        rng = np.random.default_rng(7); Fn = FE(add_noise2(W, day, rng.uniform(2, 20, len(W)), rng))
        Fa = pd.concat([Fc[tr], Fn[tr]]); ya = pd.concat([y[tr], y[tr]]); okb = Fa[BBO].notna().all(axis=1)
        lo_ = lgbo().fit(Fa[BBO][okb], ya[okb]); mo_ = mlpo().fit(Fa[BBO][okb], ya[okb])
        ph_stack = pd.Series(spred(Mc, Fc[tr]), index=hist_idx)
        def st(hist, pe):
            s_ = pd.concat([hist, pe]).sort_index(); return tune(s_, y.reindex(s_.index), pd.Series(True, index=s_.index)).reindex(pe.index)
        G = Fc[te]; praw = pd.Series(spred(Mc, G), index=idx)
        lam = first_week_scale(F0, y, tr)
        _, thr, win, per = CC
        Wf, bad, corr = recal(W, Wo, r0, F0, thr, win, per); Wfu, wts = fuse(Wf, Wo, ref); Ff = FE(Wfu)[te]
        pc = pd.Series(spred(Mc, Ff), index=idx)
        pr = pd.Series(np.clip((lo_.predict(Ff[BBO].fillna(0)) + mo_.predict(Ff[BBO].fillna(0))) / 2, 0, 1.2), index=idx)
        wg = wts["ghi"].reindex(idx).fillna(1.0); ptwin = pc.where(wg >= TAU["DKASC"], pr)
        res = {"Physics + scale": (lam * G.y_phys).clip(0, 1.2), "Stacked (static)": praw, "Stacked, self-tuned (raw sensor)": st(ph_stack, praw),
               "Twin (sensor-health layer)": st(ph_stack, ptwin)}
        for mname, p in res.items():
            m_ = p.notna() & yev.notna(); e = (p[m_] - yev[m_])
            D = pd.DataFrame({"p": p[m_], "y": yev[m_]}); gd = D.groupby(D.index.to_period("D")); nd = gd.size(); Dd = gd.sum()[nd >= 8]
            rows.append(dict(array=a, train=ytr, test=yte, ref=refname, model=mname, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), nMAE=float(e.abs().mean() * 100),
                             daily_nMAE=float((Dd.p - Dd.y).abs().mean() / Dd.y.mean() * 100), monthly_nMAE=mon(p[m_], yev[m_]),
                             recal=float((corr[idx] != 1).mean()), repaired=float(bad[idx].mean()), switched=float((wg < TAU["DKASC"]).mean()), hours=int(m_.sum())))
            PRED[(a, ytr, yte, mname)] = p.astype("float32")
        PRED[(a, ytr, yte, "y")] = yev.astype("float32")
        print(a, ytr, yte, refname, {k_[:12]: round(r["nRMSE"], 2) for k_, r in zip(res, rows[-4:])}, round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(OUTB, index=False); pd.to_pickle(PRED, OUTP)
pd.to_pickle(PRED, OUTP); R = pd.DataFrame(rows); R.to_csv(OUTB, index=False); pd.set_option("display.width", 220)
print(R.pivot_table(index="test", columns="model", values=["nRMSE", "monthly_nMAE"], aggfunc="median").round(2).to_string()); print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/build_sys.py
# ====================================================================================================
FILES['pvtwin/build_sys.py'] = r'''
"""Builds the hourly three-site system table once (same code path as experiment_cross3.py) and stores it,
so the robustness experiments can reuse it. env WEATHER_SOURCE=onsite|openmeteo."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "experiment_cross3.py")).read().split("LOSO = ")[0]
exec(compile(src, "cross3_head", "exec"))
import pandas as pd
pd.to_pickle({k: {kk: vv for kk, vv in d.items()} for k, d in SYS.items()}, f"{OUT}/sys_{SRC}.pkl")
print("saved", len(SYS), "systems", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/build_sys_w.py
# ====================================================================================================
FILES['pvtwin/build_sys_w.py'] = r'''
"""Same system table as build_sys.py, but also stores each system's weather frame and Site objects,
so that noise can be injected at the raw weather and propagated through the physics core."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "experiment_cross3.py")).read().split("LOSO = ")[0]
R = [("    F = physics_features(wdh, Site(lab, -23.762, 133.875, TZD, kwp, tech, tilt=20, azimuth=0, tracking=trk))",
      "    _s = Site(lab, -23.762, 133.875, TZD, kwp, tech, tilt=20, azimuth=0, tracking=trk); F = physics_features(wdh, _s)"),
     ('    SYS[("DKASC", lab)] = dict(F=F, y=y, train=("2024-01-01", "2024-12-31"), test=("2025-01-01", "2025-12-31"))',
      '    SYS[("DKASC", lab)] = dict(F=F, y=y, train=("2024-01-01", "2024-12-31"), test=("2025-01-01", "2025-12-31"), W=wdh, sites=[_s])'),
     ("""    F = combine([physics_features(whk, Site(sid, 22.3363, 114.2634, TZH, float(r.kw), "mono-Si", tilt=t, azimuth=(180 + a) % 360))
                 for t, a in zip(tls, azs)])""",
      """    _ss = [Site(sid, 22.3363, 114.2634, TZH, float(r.kw), "mono-Si", tilt=t, azimuth=(180 + a) % 360) for t, a in zip(tls, azs)]
    F = combine([physics_features(whk, _s2) for _s2 in _ss])"""),
     ('    SYS[("HKUST", sid)] = dict(F=F, y=y, train=HK_TR, test=HK_TE)', '    SYS[("HKUST", sid)] = dict(F=F, y=y, train=HK_TR, test=HK_TE, W=whk, sites=_ss)'),
     ('test=("2025-01-01", "2025-06-10"))', 'test=("2025-01-01", "2025-06-10"), W=wb, sites=[site])')]
for a, b in R:
    assert a in src, a[:60]; src = src.replace(a, b)
exec(compile(src, "cross3_head_w", "exec"))
import pandas as pd
pd.to_pickle({k: dict(d) for k, d in SYS.items()}, f"{OUT}/sys_w_{SRC}.pkl")
print("saved", len(SYS), round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/daily_metrics.py
# ====================================================================================================
FILES['pvtwin/daily_metrics.py'] = r'''
"""Daily-energy accuracy from saved hourly predictions (monitoring and degradation work on daily energy)."""
import os, sys, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = sys.argv[1]
D = pd.read_pickle(f"paper_out/generic/cross3_preds_{src}.pkl")
rows = []
for k, pr in D["preds"].items():
    y = D["ys"][k]
    for m, p in pr.items():
        if m.startswith("_") or p is None: continue
        j = pd.concat([y.reindex(p.index).rename("y"), p.rename("p")], axis=1)
        cnt = j.y.notna().groupby(j.index.normalize()).sum(); tot = j.y.groupby(j.index.normalize()).size()
        good = cnt[(cnt >= 0.9 * tot) & (tot >= 8)].index
        dj = j[j.index.normalize().isin(good)].dropna().groupby(lambda t: t.normalize()).sum()
        if len(dj) < 30: continue
        e = dj.p - dj.y
        rows.append(dict(site=k[0], system=k[1], method=m, daily_nRMSE=float(np.sqrt((e ** 2).mean()) / dj.y.mean() * 100),
                         daily_bias=float(e.mean() / dj.y.mean() * 100), days=len(dj)))
r = pd.DataFrame(rows); r.to_csv(f"paper_out/generic/daily_accuracy_{src}.csv", index=False)
print(r.groupby(["site", "method"])[["daily_nRMSE", "daily_bias"]].median().round(2).to_string())
'''

# ====================================================================================================
# pvtwin/dl_v2.py
# ====================================================================================================
FILES['pvtwin/dl_v2.py'] = r'''
"""Deep-learning baselines v2. The same 25-system subset (5 Australian arrays, 10 Hong Kong rooftops, 10 Brazilian plants).
Changes: inputs standardized on the training set, 64 hidden units, up to 60 epochs with early stopping (patience 8)
and learning-rate decay, noise v2 (unit-independent temperature noise, AR(1) variant), and a physics-informed
Hybrid-Transformer that sees the physics features and predicts the residual y - y_phys. For DKASC and HKUST the
sequence models are also evaluated on fused inputs (causal sensor-online fusion)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
import torch, torch.nn as nn
torch.set_num_threads(1); torch.manual_seed(0)
exec(open(os.path.join(HERE, "noise_fair.py")).read().split("rows = []")[0])
exec(open(os.path.join(HERE, "v2common.py")).read())
L = 6; H = 64; FEAT = ["ghi_k", "temp", "kt", "cos_zenith", "hs", "hc"]; HFEAT = GEN_FEATS
class LSTM(nn.Module):
    def __init__(s, d): super().__init__(); s.r = nn.LSTM(d, H, batch_first=True); s.o = nn.Linear(H, 1)
    def forward(s, x): h, _ = s.r(x); return s.o(h[:, -1]).squeeze(-1)
class CNNLSTM(nn.Module):
    def __init__(s, d): super().__init__(); s.c = nn.Conv1d(d, H, 3, padding=1); s.r = nn.LSTM(H, H, batch_first=True); s.o = nn.Linear(H, 1)
    def forward(s, x): z = torch.relu(s.c(x.transpose(1, 2))).transpose(1, 2); h, _ = s.r(z); return s.o(h[:, -1]).squeeze(-1)
class TRF(nn.Module):
    def __init__(s, d):
        super().__init__(); s.i = nn.Linear(d, H); s.p = nn.Parameter(torch.zeros(1, L, H))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 4, 2 * H, dropout=0.1, batch_first=True), 2); s.o = nn.Linear(H, 1)
    def forward(s, x): return s.o(s.e(s.i(x) + s.p)[:, -1]).squeeze(-1)
ARCH = {"LSTM": (LSTM, FEAT, False), "CNN-LSTM": (CNNLSTM, FEAT, False), "Transformer": (TRF, FEAT, False),
        "Hybrid-Transformer": (TRF, HFEAT, True)}
def windows(F, pos, cols, mu, sd):
    X = ((F[cols] - mu) / sd).fillna(0).values.astype(np.float32)
    return np.stack([X[pos - (L - 1) + j] for j in range(L)], axis=1)
def train(Xtr, ytr, cls):
    n = len(Xtr); perm = np.random.default_rng(0).permutation(n); v = perm[: n // 10]; t = perm[n // 10:]
    torch.manual_seed(0); m = cls(Xtr.shape[2]); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3); lossf = nn.MSELoss()
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32); best, bs, wait = 1e9, None, 0
    for ep in range(60):
        m.train()
        for b in np.array_split(np.random.default_rng(ep).permutation(t), max(1, len(t) // 256)):
            opt.zero_grad(); l = lossf(m(Xt[b]), yt[b]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = float(lossf(m(Xt[v]), yt[v]))
        sch.step(vl)
        if vl < best - 1e-7: best, bs, wait = vl, {k: x.clone() for k, x in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 8: break
    m.load_state_dict(bs); m.eval(); return m, ep + 1
pick = [k for k in SYS if k[0] == "DKASC"] + sorted([k for k in SYS if k[0] == "HKUST"])[:10] + sorted([k for k in SYS if k[0] == "BR-PVGen"])[:10]
OUTF = f"{OUT}/dl_v2.csv"; rows = []
for i, key in enumerate(pick):
    ii = list(SYS).index(key); d = SYS[key]; W, sites, y = d["W"], d["sites"], d["y"]
    F0 = feats(W, sites); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
    pos = np.arange(len(F0)); tr &= pos >= L; te &= pos >= L
    onl = key[0] in _ONL
    if onl: src, Wo, ref = pick_online(key[0], W, tr)
    rng = np.random.default_rng(1000 + ii); Fn = feats(add_noise2(W, day, rng.uniform(2, 20, len(W)), rng), sites)
    ptr, pte = pos[tr], pos[te]; yph_tr = F0.y_phys.values[tr]; yte = y.values[te]; ytr = y.values[tr].astype(np.float32)
    tests = [("clean", "clean", W)] + [("white", s, add_noise2(W, day, s, np.random.default_rng(10 * s + 77 * ii))) for s in SNRS] \
          + [("AR(1) 0.9", s, add_noise2(W, day, s, np.random.default_rng(500 + s + 77 * ii), rho=0.9)) for s in [5, 2]]
    TF = [(nt, s, feats(Wt, sites), (feats(fuse(Wt, Wo, ref)[0], sites) if onl else None)) for nt, s, Wt in tests]
    for arch, (cls, cols, hyb) in ARCH.items():
        mu = F0[cols][tr].mean(); sd = F0[cols][tr].std().replace(0, 1)
        Xc = windows(F0, ptr, cols, mu, sd); Xn = windows(Fn, ptr, cols, mu, sd)
        tgt = (ytr - yph_tr).astype(np.float32) if hyb else ytr
        tgt_n = (ytr - Fn.y_phys.values[tr]).astype(np.float32) if hyb else ytr
        for regime, (Xa, ya) in {"clean": (Xc, tgt), "noise injection": (np.concatenate([Xc, Xn]), np.concatenate([tgt, tgt_n]))}.items():
            ok = np.isfinite(ya); m, ep = train(Xa[ok], ya[ok], cls)
            for nt, s, Ft, Ff in TF:
                for inp, FF in [("raw", Ft)] + ([("fused", Ff)] if onl and arch in ("Transformer", "Hybrid-Transformer") else []):
                    with torch.no_grad(): p = m(torch.tensor(windows(FF, pte, cols, mu, sd))).numpy()
                    if hyb: p = p + FF.y_phys.values[te]
                    rows.append(dict(site=key[0], system=key[1], model=arch, training=regime, inputs=inp, noise=nt, snr=s, seed=0, epochs=ep, nRMSE=nrmse(p, yte)))
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
pd.DataFrame(rows).to_csv(OUTF, index=False); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/dm_nowcast_v11.py
# ====================================================================================================
FILES['pvtwin/dm_nowcast_v11.py'] = r'''
"""Hourly predictions of the twin and of the baselines on all 67 systems, saved for the Diebold-Mariano tests.
The twin (physics-residual Extra Trees, self-tuned) and its static version come from et_main_v10.py. The baselines are
refitted here on the same training year with the settings of Table 4: physics core with the first-week scale, PVUSA
regression, black-box LightGBM, XGBoost, random forest and MLP, and the physics-residual LightGBM with time features.
Every baseline receives the same hourly self-tuning as the twin, so that the tests compare the learners."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "noise_fair.py")).read().split("rows = []")[0])
TW = pd.read_pickle(f"{OUT}/estimation_v10_pred.pkl")
FULL = GEN_FEATS + ["hs", "hc", "ds", "dc"]
def addcal(F):
    F = F.copy(); d = F.index.dayofyear; F["ds"] = np.sin(2 * np.pi * d / 365.25); F["dc"] = np.cos(2 * np.pi * d / 365.25); return F
def tune(p, yv, valid):
    use = (p > 0.1) & yv.notna() & valid
    num = yv.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
LGB = dict(n_estimators=600, learning_rate=0.04, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1, n_jobs=2)
SAVE = {}; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if key not in TW: continue
    W, sites, y = d["W"], d["sites"], d["y"]
    F = addcal(feats(W, sites)); tr = mask(F, y, d["train"]); te = mask(F, y, d["test"]); allok = mask(F, y, (d["train"][0], d["test"][1]))
    if tr.sum() < 300 or te.sum() < 300: continue
    if F.index[tr].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0
    # first-week scale: median of y / y_phys over clear, high-sun hours of the first seven days of training data
    t_start = F.index[tr].min(); wk = tr & (F.index < t_start + pd.Timedelta(days=7))
    cl = wk & (F.kt > 0.5).values & (F.zenith < 70).values & (y > 0.1).values & (F.y_phys > 0.05).values
    lam = float(np.median((y[cl] / F.y_phys[cl]).values)) if cl.sum() >= 5 else 1.0
    M = fit_all(F[tr], y[tr], lam)
    m = lgb.LGBMRegressor(**LGB).fit(F.loc[tr, FULL], y[tr] - F.y_phys[tr])
    M["Hybrid + time, LightGBM"] = lambda G, m=m: G.y_phys + m.predict(G[FULL])
    M.pop("Hybrid (proposed)", None)
    valid = pd.Series(allok, index=F.index); G = F[allok]
    out = pd.DataFrame({"y": y, "test": te}, index=F.index)
    for name, f in M.items():
        p = pd.Series(np.nan, index=F.index); p[allok] = np.clip(np.asarray(f(G)), 0, 1.2)
        out[name] = tune(p, y, valid).clip(0, 1.2)
    T = TW[key].reindex(F.index)
    out["Twin (Extra Trees, self-tuned)"] = T["main"]; out["Extra Trees, static"] = T["static"]
    out["lam"] = lam
    SAVE[key] = out.astype({"test": bool})
    print(i, key, round(time.time() - t0), "s", flush=True)
pd.to_pickle(SAVE, f"{OUT}/dm_nowcast_v11_pred.pkl"); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/dm_tests_v11.py
# ====================================================================================================
FILES['pvtwin/dm_tests_v11.py'] = r'''
"""Pairwise Diebold-Mariano tests on squared errors.
Nowcast: twin and baselines on all 67 systems, per site. Forecast: DKASC with NWP, per horizon.
The loss differential of two models is averaged over the systems of a site and the daylight hours of each test day
(one value per day). DM statistic with a Newey-West (Bartlett) variance, lag 7 days, the Harvey-Leybourne-Newbold
small-sample factor (h = 1 day) and a t distribution with T-1 degrees of freedom; Benjamini-Hochberg adjustment over the
pairs of one panel. Negative statistic: the row model has the lower squared error."""
import os, itertools, numpy as np, pandas as pd
from scipy import stats
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = "paper_out/generic"
LAG = 7

def dm(dd):
    d = np.asarray(dd, float); d = d[np.isfinite(d)]; T = len(d)
    if T < 20: return np.nan, np.nan, T
    m = d.mean(); x = d - m
    v = (x @ x) / T
    for k in range(1, LAG + 1): v += 2 * (1 - k / (LAG + 1)) * (x[k:] @ x[:-k]) / T
    s = m / np.sqrt(v / T) * np.sqrt((T - 1) / T)
    return float(s), float(2 * stats.t.sf(abs(s), T - 1)), T

def bh(p):
    p = np.asarray(p, float); ok = np.isfinite(p); q = np.full_like(p, np.nan); n = ok.sum()
    if n == 0: return q
    idx = np.where(ok)[0]; order = idx[np.argsort(p[ok])]; ranked = p[order] * n / np.arange(1, n + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1); return q

def daily_diff(frames, a, b):
    """frames: list of DataFrames (one per system) with columns y, a, b on test daylight hours (index: target time)."""
    parts = []
    for F in frames:
        g = F[["y", a, b]].dropna()
        if len(g) == 0: continue
        parts.append(((g[a] - g.y) ** 2 - (g[b] - g.y) ** 2).rename("d"))
    if not parts: return pd.Series(dtype=float)
    D = pd.concat(parts); return D.groupby(D.index.normalize()).mean()

def panel(frames, models, label):
    rows = []
    for a, b in itertools.permutations(models, 2):
        s, p, T = dm(daily_diff(frames, a, b)); rows.append(dict(panel=label, row=a, col=b, dm=s, p=p, days=T))
    R = pd.DataFrame(rows)
    # one adjustment per unordered pair (the ordered pair only flips the sign)
    key = R.apply(lambda r: tuple(sorted((r.row, r.col))), axis=1); first = ~key.duplicated()
    q = pd.Series(bh(R.p[first].values), index=key[first].values)
    R["p_bh"] = [q[k] for k in key]; return R

out = []
# ---------------- nowcast, per site
NC = pd.read_pickle(f"{OUT}/dm_nowcast_v11_pred.pkl")
NAMES = {"Twin (Extra Trees, self-tuned)": "Twin", "Extra Trees, static": "Twin, static", "Hybrid + time, LightGBM": "Hybrid LightGBM",
         "LightGBM": "LightGBM", "XGBoost": "XGBoost", "Random forest": "Random forest", "MLP": "MLP", "PVUSA regression": "PVUSA",
         "Physics + scale": "Physics + scale"}
for site in ["DKASC", "HKUST", "BR-PVGen"]:
    frames = []
    for (s_, sy), F in NC.items():
        if s_ != site: continue
        G = F[F.test].rename(columns=NAMES)[["y"] + list(NAMES.values())]; frames.append(G)
    out.append(panel(frames, list(NAMES.values()), f"nowcast {site}"))
# ---------------- forecast, DKASC with NWP
HAVE_FC = os.path.exists(f"{OUT}/forecast_v11_nwp_pred.pkl") and os.path.exists(f"{OUT}/forecast_dl11_nwp_pred.pkl")
FC = pd.read_pickle(f"{OUT}/forecast_v11_nwp_pred.pkl") if HAVE_FC else {}; TR = pd.read_pickle(f"{OUT}/forecast_dl11_nwp_pred.pkl") if HAVE_FC else {}
FM = ["Extra Trees", "Stacked ensemble", "LightGBM", "CatBoost", "MLP", "Transformer", "NWP + physics", "Persistence"]
for h in ([1, 6, 24] if HAVE_FC else []):
    frames = []
    for (s_, sy, hh), F in FC.items():
        if hh != h: continue
        G = F[F.test].copy()
        tr = TR.get((s_, sy, hh)); G["Transformer"] = tr.reindex(G.index) if tr is not None else np.nan
        G.index = G.index + pd.Timedelta(hours=h); frames.append(G[["y"] + FM])
    out.append(panel(frames, FM, f"forecast {h} h"))
R = pd.concat(out); R.to_csv(f"{OUT}/dm_v11.csv", index=False)
pd.set_option("display.width", 250)
for p_, g in R.groupby("panel", sort=False):
    print(p_, "days", int(g.days.median()))
    print(g.pivot(index="row", columns="col", values="dm").round(1).to_string())
'''

# ====================================================================================================
# pvtwin/dt_build_v2.py
# ====================================================================================================
FILES['pvtwin/dt_build_v2.py'] = r'''
"""Data package for the digital-twin dashboard v2 (dashboard/data.json). Hourly replay with:
nowcast of the main model (stacked + self-tuning) with adaptive P10-P90 band, static model, self-tuning factor;
forecasts 1, 6 and 24 h ahead (Extra Trees; with NWP at DKASC); day-ahead curve; sensor-health layer on DKASC with an
injected pyranometer fault (calibration offset, then a frozen reading) handled by the repair/recalibration and fusion
rules; degradation/RUL from the eleven-year analysis (DKASC); alerts; model card metrics."""
import os, sys, json, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "robust_main.py")).read().split("rows = []; t0 = time.time()")[0])
fsrc = open(os.path.join(HERE, "forecast_v1.py")).read()
exec(fsrc[fsrc.index("def clearsky_W("):fsrc.index("def lgbfit(")])
from sklearn.ensemble import ExtraTreesRegressor
import pvlib
E = pd.read_pickle(f"{OUT}/estimation_final_pred.pkl"); R = pd.read_csv(f"{OUT}/estimation_final.csv")
RUL = pd.read_csv("paper_out/multiyear/rul_multiyear.csv").set_index("array")
SITES = {"DKASC": dict(name="Alice Springs, Australia", climate="Hot desert", window=("2025-02-10", "2025-02-18"), systems=None, nwp=True,
                       fault=dict(start="2025-02-07 12:00", end="2025-02-19 00:00", stuck=("2025-02-15 10:00", "2025-02-15 16:00"))),
         "HKUST": dict(name="Hong Kong (HKUST campus)", climate="Humid subtropical, urban", window=("2022-07-10", "2022-07-18"), systems=["CYT__Station_1_", "LSK_North", "SQ1"], nwp=False, fault=None),
         "BR-PVGen": dict(name="Brazil (BR-PVGen plants)", climate="Tropical / subtropical", window=("2025-02-03", "2025-02-11"), systems=["PS_001", "PS_003", "PS_009"], nwp=False, fault=None)}
INFO = {"A1": ("Eco-Kinetics", "mono-Si", "dual-axis tracker"), "A2": ("Kaneka", "a-Si", "fixed"), "A3": ("Calyxo", "CdTe", "fixed"), "A4": ("Winaico", "poly-Si", "fixed"), "A5": ("Q CELLS", "poly-Si", "fixed")}
NWP = False
def et_forecasts(d, W, y, sites, k, use_nwp):
    global NWP
    NWP = use_nwp
    F0 = feats(W, sites); Wc, gcs = clearsky_W(W, sites[0]); Fcs = feats(Wc, sites); Fcs["y_phys"] = k * Fcs.y_phys
    out = {}
    for h in (1, 6, 24):
        X = build(F0, Fcs, y, W, gcs, h, load_nwp(W, sites, k, h) if use_nwp else None)
        fe = FEATS + (NFEATS if use_nwp else []); tz = X.index.tz
        ok = (X.target.notna() & (X.zen_T < 85) & X.ycs_T.notna() & X.kc_last.notna()).values
        tr = ok & (X.index >= pd.Timestamp(d["train"][0], tz=tz)).__array__() & ((X.index + pd.Timedelta(hours=h)) < pd.Timestamp(d["train"][1], tz=tz) + pd.Timedelta(days=1)).__array__()
        m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.7, n_jobs=2, random_state=42).fit(X.loc[tr, fe].fillna(0), X.target[tr])
        p = pd.Series(np.clip(m.predict(X[fe].fillna(0)), 0, 1.2), index=X.index + pd.Timedelta(hours=h))       # indexed by TARGET time
        night = pd.Series(Fcs.y_phys.values, index=Fcs.index).reindex(p.index) < 0.005
        out[h] = p.where(~night, 0.0)
    return out
def r3(s, f=1.0): return [None if (v is None or not np.isfinite(v)) else round(float(v) * f, 4) for v in s]
pkg = {"meta": dict(title="PV Digital Twin", built=time.strftime("%Y-%m-%d"), note="Replay of measured data (test periods); all model outputs are causal."), "sites": []}
for site, cfg in SITES.items():
    keys = [k for k in SYS if k[0] == site and (cfg["systems"] is None or k[1] in cfg["systems"])]
    w0, w1 = cfg["window"]; arrays = []; tz = None
    for key in keys:
        d = SYS[key]; W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
        if W.index.freq is None: W = W.asfreq("h"); y = y.reindex(W.index)
        tz = W.index.tz; sel = (W.index >= pd.Timestamp(w0, tz=tz)) & (W.index < pd.Timestamp(w1, tz=tz) + pd.Timedelta(days=1))
        idx = W.index[sel]; Ek = E[key].reindex(idx)
        fc = et_forecasts(d, W, y, sites, k, cfg["nwp"]); fc = {h: s.reindex(idx) for h, s in fc.items()}
        rk = R[(R.site == site) & (R.system == key[1]) & (R.model == "main (validation-selected)")].iloc[0]
        a = dict(id=key[1] if site != "DKASC" else key[1], kWp=float(sites[0].kwp), tech=sites[0].technology, mount=sites[0].tracking,
                 maker=INFO.get(key[1], ("", "", ""))[0], actual=r3(Ek.y), nowcast=r3(Ek.main), static=r3(Ek.static), lo=r3(Ek.lo3), hi=r3(Ek.hi3),
                 f1=r3(fc[1]), f6=r3(fc[6]), f24=r3(fc[24]),
                 metrics=dict(nRMSE=round(rk.nRMSE, 2), nMAE=round(rk.nMAE, 2), daily=round(rk.daily_nMAE, 2), monthly=round(rk.monthly_nMAE, 2)))
        # sensor-health scenario (DKASC): injected pyranometer fault, handled by the twin
        if cfg["fault"] is not None:
            F0 = addcal(feats(W, sites)); tr = mask(F0, y, d["train"]); src, Wo, ref = pick_online(site, W, tr)
            if F0.index[tr].dayofyear.nunique() < 330: F0[["ds", "dc"]] = 0.0
            cal = F0[["ds", "dc"]]; F0 = with_online(F0, Wo)
            wst = stack_fit(F0, y, tr); Mc = members(F0[tr], y[tr], wst)
            fs, fe_, (s0, s1) = pd.Timestamp(cfg["fault"]["start"], tz=tz), pd.Timestamp(cfg["fault"]["end"], tz=tz), [pd.Timestamp(x, tz=tz) for x in cfg["fault"]["stuck"]]
            Wk = W.copy(); off = (Wk.index >= fs) & (Wk.index < fe_); Wk.loc[off, "ghi"] *= 0.85
            st = (Wk.index >= s0) & (Wk.index < s1); Wk.loc[st, "ghi"] = float(Wk.ghi[Wk.index[st][0]])
            FE = lambda Wx: with_online(feats(Wx, sites).join(cal), Wo)
            Fk = FE(Wk); thr, win = SEL[site]
            Wf, bad, corr = repair_recal(Wk, Wo, ref["ghi"][0], Fk, thr, win, 0)
            Wfu, wts = fuse(Wf, Wo, ref)
            # noise-robust ensemble (online features, noise injection) used when the sensor weight falls below tau = 0.5
            day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values; rng = np.random.default_rng(7)
            Fn = FE(add_noise2(W, day, rng.uniform(2, 20, len(W)), rng)); Fa = pd.concat([F0[tr], Fn[tr]]); ya = pd.concat([y[tr], y[tr]])
            okb = Fa[BBO].notna().all(axis=1); lo_ = lgbo().fit(Fa[BBO][okb], ya[okb]); mo_ = mlpo().fit(Fa[BBO][okb], ya[okb])
            Ffu = FE(Wfu)[sel]; wg = wts["ghi"].reindex(idx).fillna(1.0).values
            p_rob = np.clip((lo_.predict(Ffu[BBO]) + mo_.predict(Ffu[BBO].fillna(0))) / 2, 0, 1.2)
            p_raw = pd.Series(spred(Mc, Fk[sel]), index=idx); p_twin = pd.Series(np.where(wg >= 0.5, spred(Mc, Ffu), p_rob), index=idx)
            # the self-tuning factor of the main model is applied to both, so that only the sensor handling differs
            fac = (Ek.main / Ek.static).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.7, 1.3)
            ghi_on = Wo.ghi.reindex(idx) * ref["ghi"][0]
            status = np.where(bad.reindex(idx).fillna(False), "repaired", np.where(corr.reindex(idx).fillna(1.0) != 1.0, "recalibrated", "ok"))
            a.update(sensor=dict(ghi_sensor=r3(Wk.ghi.reindex(idx), 1), ghi_online=r3(ghi_on, 1), ghi_used=r3(Wfu.ghi.reindex(idx), 1),
                                 weight=r3(wts["ghi"].reindex(idx)), ratio=r3((1 / corr).reindex(idx)), status=[str(v) for v in status],
                                 fault=[bool(v) for v in (((idx >= fs) & (idx < fe_)) | ((idx >= s0) & (idx < s1)))], source=src),
                     nowcast_raw_sensor=r3((p_raw * fac).clip(0, 1.2)), nowcast=r3((p_twin * fac).clip(0, 1.2)))
        # health (DKASC, eleven-year sensor-free analysis)
        if site == "DKASC":
            if key[1] in RUL.index:
                h = RUL.loc[key[1]]; sig = bool(h.P_loss >= 0.95); cap = lambda v: None if v > 50 else round(float(v), 1)
                a.update(health=dict(plr=round(h.PLR, 2), plr_lo=round(h.PLR_lo, 2), plr_hi=round(h.PLR_hi, 2), soh=round(h.SOH, 3), soh_lo=round(h.SOH_lo, 3), soh_hi=round(h.SOH_hi, 3),
                                     rul=cap(h.RUL) if sig else None, rul_lo=cap(h.RUL_p10) if sig else None, rul_hi=cap(h.RUL_p90) if sig else None, p_eol=round(float(h.P_EOL), 2),
                                     p_loss=round(float(h.P_loss), 2), installed=int(h.installed), significant=sig))
            else: a.update(health=dict(note="Not assessed: sub-arrays offline 2016-2021"))
        else: a.update(health=dict(note="Not assessed: commissioning dates not published"))
        arrays.append(a); print(site, key[1], flush=True)
    t = [ts.strftime("%Y-%m-%dT%H:%M") for ts in idx]
    pkg["sites"].append(dict(id=site.lower().replace("-", ""), name=cfg["name"], climate=cfg["climate"], tz=str(tz), t=t, nwp=cfg["nwp"],
                             model="Physics core + stacked ensemble + hourly self-tuning; forecasts: Extra Trees" + (" with NWP" if cfg["nwp"] else " (measurements only)"),
                             arrays=arrays))
os.makedirs("dashboard", exist_ok=True); json.dump(pkg, open("dashboard/data_raw.json", "w"), separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); print("saved", os.path.getsize("dashboard/data_raw.json") // 1024, "kB")
'''

# ====================================================================================================
# pvtwin/dt_post_v2.py
# ====================================================================================================
FILES['pvtwin/dt_post_v2.py'] = r'''
"""Post-processing of dashboard/data.json: self-tuning factor per hour, and for the sensor-fault replay the static model and the
P10-P90 band re-expressed around the twin's (sensor-handled) prediction."""
import json, numpy as np, pandas as pd
E = pd.read_pickle("paper_out/generic/estimation_final_pred.pkl"); D = json.load(open("dashboard/data_raw.json"))
keymap = {"dkasc": "DKASC", "hkust": "HKUST", "brpvgen": "BR-PVGen"}
f = lambda L: np.array([np.nan if v is None else v for v in L], float)
r = lambda a: [None if not np.isfinite(v) else round(float(v), 4) for v in a]
for s in D["sites"]:
    for a in s["arrays"]:
        Ek = E[(keymap[s["id"]], a["id"])]; idx = pd.DatetimeIndex(pd.to_datetime(s["t"])).tz_localize(Ek.index.tz, ambiguous="NaT", nonexistent="NaT")
        Ek = Ek.reindex(idx); fac = (Ek.main / Ek.static).where(Ek.static > 0.02).clip(0.7, 1.3).values
        a["factor"] = r(fac)
        if "lo_aci" in Ek: a["lo"] = r(Ek.lo_aci.values); a["hi"] = r(Ek.hi_aci.values)       # adaptive conformal 80 % band
        if "sensor" in a:
            now = f(a["nowcast"]); main = Ek.main.values; rat = np.where(main > 0.005, now / np.maximum(main, 1e-6), np.nan)
            a["lo"] = r(np.where(np.isfinite(rat), f(a["lo"]) * rat, f(a["lo"]))); a["hi"] = r(np.where(np.isfinite(rat), f(a["hi"]) * rat, f(a["hi"])))
            facf = np.where(np.isfinite(fac), fac, 1.0); a["static"] = r(now / facf); a["nowcast_raw_sensor"] = a["nowcast_raw_sensor"]
json.dump(D, open("dashboard/data.json", "w"), separators=(",", ":")); print("ok")
'''

# ====================================================================================================
# pvtwin/econ_pakistan.py
# ====================================================================================================
FILES['pvtwin/econ_pakistan.py'] = r'''
"""Is rooftop PV in Pakistan a good investment, and how uncertain is that? Economic layer of the twin.
Per kWp (south, tilt = latitude) at the nine ESMAP stations: first-year yield from ground-measured GHI through the
physics core, and from Open-Meteo / NASA POWER over the same days (what a sensor-free calculator would assume);
lifetime value under the 2026 net-billing rules with degradation drawn from the eleven-year sensor-free PLR samples of
the DKASC crystalline arrays (A4, A5). All money in real 2026 PKR."""
import os, sys, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(HERE))
from pvtwin import Site, physics_features
U = "data/raw"
C = {  # name: (qc, lat, lon, open-meteo, nasa)
 "Islamabad": ("solar-measurementspakistanislamabadwb-esmapqc.csv", 33.6419, 72.9838, "open-meteo-33.64N73.03E565m.csv", "POWER_Point_Hourly_20141025_20170430_033d64N_072d98E_UTC.csv"),
 "Peshawar": ("solar-measurementspakistanpeshawarwb-esmapqc.csv", 34.0017, 71.4854, "open-meteo-33.99N71.46E370m.csv", "POWER_Point_Hourly_20150401_20170531_034d00N_071d49E_UTC.csv"),
 "Lahore": ("solar-measurementspakistanlahorewb-esmapqc.csv", 31.6946, 74.2441, "open-meteo-31.67N74.24E209m.csv", "POWER_Point_Hourly_20141022_20170501_031d69N_074d24E_UTC.csv"),
 "Multan": ("solar-measurementspakistanmultanwb-esmapqc.csv", 30.1654, 71.4978, "open-meteo-30.19N71.47E125m.csv", "POWER_Point_Hourly_20141001_20170531_030d16N_071d50E_UTC.csv"),
 "Bahawalpur": ("solar-measurementspakistanbahawalpurwb-esmapqc.csv", 29.325, 71.819, "open-meteo-29.35N71.83E120m.csv", "POWER_Point_Hourly_20141001_20170531_029d32N_071d82E_UTC.csv"),
 "Quetta": ("solar-measurementspakistanquettawb-esmapqc.csv", 30.2708, 66.9398, "open-meteo-30.26N66.92E1584m.csv", "POWER_Point_Hourly_20150901_20170531_030d27N_066d94E_UTC.csv"),
 "Khuzdar": ("solar-measurementspakistankhuzdarwb-esmapqc.csv", 27.8178, 66.6294, "open-meteo-27.80N66.61E1254m.csv", "POWER_Point_Hourly_20150922_20170501_027d82N_066d63E_UTC.csv"),
 "Hyderabad": ("solar-measurementspakistanhyderabadwb-esmapqc.csv", 25.4134, 68.2595, "open-meteo-25.41N68.26E57m.csv", "POWER_Point_Hourly_20150421_20170501_025d41N_068d26E_UTC.csv"),
 "Karachi": ("solar-measurementspakistankarachiwb-esmapqc.csv", 24.9334, 67.1116, "open-meteo-24.92N67.06E43m.csv", "POWER_Point_Hourly_20150422_20170501_024d93N_067d11E_UTC.csv")}
def ground(qc):
    g = pd.read_csv(f"{U}/{qc}", usecols=["time", "ghi_pyr", "air_temperature"]); g["time"] = pd.to_datetime(g.time)
    g = g.set_index("time"); g.index = g.index.tz_localize("UTC") - pd.Timedelta(hours=5) - pd.Timedelta(minutes=5)
    g.loc[~g.ghi_pyr.between(-10, 1500), "ghi_pyr"] = np.nan; g["ghi_pyr"] = g.ghi_pyr.clip(lower=0)
    h = g.resample("1h").mean().where(g.ghi_pyr.resample("1h").count() >= 5); h.index = h.index + pd.Timedelta(minutes=30)
    return pd.DataFrame({"ghi": h.ghi_pyr, "temp": h.air_temperature})
def online(omf, naf):
    d = pd.read_csv(f"{U}/{omf}", skiprows=3); d.columns = [c.split(" (")[0] for c in d.columns]
    om = pd.DataFrame({"ghi": d.shortwave_radiation.values, "temp": d.temperature_2m.values}, index=pd.to_datetime(d.time).dt.tz_localize("UTC") - pd.Timedelta(minutes=30))
    lines = open(f"{U}/{naf}").readlines(); k = [i for i, l in enumerate(lines) if l.startswith("YEAR")][0]; n = pd.read_csv(f"{U}/{naf}", skiprows=k)
    na = pd.DataFrame({"ghi": n.ALLSKY_SFC_SW_DWN.values, "temp": n.T2M.values}, index=pd.to_datetime(dict(year=n.YEAR, month=n.MO, day=n.DY, hour=n.HR)).dt.tz_localize("UTC") + pd.Timedelta(minutes=30)).replace(-999, np.nan)
    return om, na
Y = {}
for name, (qc, lat, lon, omf, naf) in C.items():
    site = Site(name, lat, lon, "Asia/Karachi", 1.0, "mono-Si", tilt=round(lat), azimuth=180)
    gw = ground(qc); om, na = online(omf, naf)
    P = {}
    for src, w in [("ground", gw), ("Open-Meteo", om.reindex(gw.index)), ("NASA POWER", na.reindex(gw.index))]:
        F = physics_features(w.dropna().tz_convert("Asia/Karachi"), site); P[src] = F.y_phys.reindex(gw.index.tz_convert("Asia/Karachi"))
    J = pd.DataFrame(P); day = J.index.normalize()
    ok = J.notna().all(axis=1); cnt = ok.groupby(day).sum(); full = cnt[cnt >= 20].index           # days with >= 20 valid hours
    D = J[ok].groupby(day[ok]).sum().loc[full]
    # yield per calendar month (mean daily) -> annual, so that seasons are weighted equally
    m = D.groupby(D.index.month).mean(); Y[name] = {s: float((m[s] * pd.Series([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], index=range(1, 13))).sum()) for s in m.columns}
    Y[name]["days"] = int(len(D)); Y[name]["months_covered"] = int(m.notna().all(axis=1).sum())
    print(name, {k: round(v, 1) if isinstance(v, float) else v for k, v in Y[name].items()}, flush=True)
# ---------------- economics ----------------
S = pd.read_pickle("paper_out/multiyear/plr_online_samples.pkl")
plr = np.concatenate([S[(a, s)] for a in ("A4", "A5") for s in ("Open-Meteo", "NASA POWER")]) / 100
BASE = dict(capex=120000, om=0.01, inv_repl=0.15, inv_year=12, self_use=0.6, retail=40.0, buyback=8.13, disc=0.08, life=25, fee=1000)
def finance(y1, d, p=BASE, n_mc=None):
    yrs = np.arange(1, p["life"] + 1)
    e = y1 * (1 + np.atleast_1d(d))[:, None] ** (yrs - 1)                       # kWh per kWp
    val = p["self_use"] * p["retail"] + (1 - p["self_use"]) * p["buyback"]
    cash = e * val - p["om"] * p["capex"]; cash[:, p["inv_year"] - 1] -= p["inv_repl"] * p["capex"]
    cap = p["capex"] + p["fee"]; df = (1 + p["disc"]) ** -yrs
    npv = (cash * df).sum(1) - cap
    def frac(cf):
        cum = np.cumsum(cf, 1); out = []
        for c, f in zip(cum, cf):
            if not (c >= cap).any(): out.append(np.nan); continue
            k = int(np.argmax(c >= cap)); prev = c[k - 1] if k else 0.0; out.append(k + (cap - prev) / f[k])
        return np.array(out)
    pb = frac(cash); dpb = frac(cash * df)
    lcoe = (cap + ((p["om"] * p["capex"]) * df).sum() + p["inv_repl"] * p["capex"] * df[p["inv_year"] - 1]) / (e * df).sum(1)
    return dict(npv=npv, pb=pb, dpb=dpb, lcoe=lcoe, e_life=e.sum(1))
R = []
for name in C:
    g = Y[name]["ground"]; fz = finance(g, plr)
    q = lambda v, a: float(np.nanpercentile(v, a))
    row = dict(city=name, yield_ground=g, yield_OM=Y[name]["Open-Meteo"], yield_NASA=Y[name]["NASA POWER"],
               bias_OM=100 * (Y[name]["Open-Meteo"] / g - 1), bias_NASA=100 * (Y[name]["NASA POWER"] / g - 1),
               npv_p50=q(fz["npv"], 50), npv_p10=q(fz["npv"], 10), npv_p90=q(fz["npv"], 90), pb_p50=q(fz["pb"], 50), dpb_p50=q(fz["dpb"], 50),
               lcoe_p50=q(fz["lcoe"], 50), lcoe_p10=q(fz["lcoe"], 10), lcoe_p90=q(fz["lcoe"], 90), elife_p50=q(fz["e_life"], 50), elife_p10=q(fz["e_life"], 10), elife_p90=q(fz["e_life"], 90))
    for src in ("Open-Meteo", "NASA POWER"):          # what a calculator driven by online data would promise
        f2 = finance(Y[name][src], plr); row[f"npv_p50_{src}"] = q(f2["npv"], 50); row[f"dpb_p50_{src}"] = q(f2["dpb"], 50); row[f"pb_p50_{src}"] = q(f2["pb"], 50)
    # old net metering (buyback 25.9) for comparison
    p0 = dict(BASE, buyback=25.9); f0 = finance(g, plr, p0); row["npv_p50_netmetering"] = q(f0["npv"], 50); row["dpb_p50_netmetering"] = q(f0["dpb"], 50); row["pb_p50_netmetering"] = q(f0["pb"], 50)
    # undetected fault: 20 % of capacity lost for 180 days (no monitoring) vs 1 day (twin alarm)
    val = BASE["self_use"] * BASE["retail"] + (1 - BASE["self_use"]) * BASE["buyback"]
    row["fault_loss_180d"] = 0.2 * g * 180 / 365 * val; row["fault_loss_1d"] = 0.2 * g * 1 / 365 * val
    R.append(row)
R = pd.DataFrame(R); R.to_csv("paper_out/pakistan/economics.csv", index=False)
pd.set_option("display.width", 250); print(R.round(1).to_string(index=False))
# sensitivity (Lahore and Karachi, median PLR)
sens = []
for name in ("Lahore", "Karachi", "Quetta"):
    g = Y[name]["ground"]
    for k, vals in dict(capex=[90000, 120000, 180000], self_use=[0.4, 0.6, 0.8], retail=[33.1, 40.0, 47.69], buyback=[8.13, 11.0], disc=[0.05, 0.08, 0.12]).items():
        for v in vals:
            f = finance(g, np.median(plr), dict(BASE, **{k: v})); sens.append(dict(city=name, param=k, value=v, npv=float(f["npv"][0]), dpb=float(f["dpb"][0]), pb=float(f["pb"][0]), lcoe=float(f["lcoe"][0])))
    for d in (0.0, -0.005, -0.01, -0.02):
        f = finance(g, d); sens.append(dict(city=name, param="plr", value=d * 100, npv=float(f["npv"][0]), dpb=float(f["dpb"][0]), pb=float(f["pb"][0]), lcoe=float(f["lcoe"][0])))
S2 = pd.DataFrame(sens); S2.to_csv("paper_out/pakistan/economics_sensitivity.csv", index=False); print(S2.round(2).to_string(index=False))
json.dump(dict(base=BASE, plr_median=float(np.median(plr) * 100), plr_p10=float(np.percentile(plr, 10) * 100), plr_p90=float(np.percentile(plr, 90) * 100), yields=Y), open("paper_out/pakistan/economics.json", "w"), indent=1)
'''

# ====================================================================================================
# pvtwin/estimation_final.py
# ====================================================================================================
FILES['pvtwin/estimation_final.py'] = r'''
"""Final main model (all 67 systems, hourly): stacked ensemble with self-tuning, prediction intervals and multi-resolution
errors. Saves the hourly predictions for the paper figures and the digital-twin dashboard.
 * stacked ensemble as in estimation_models.py (seasonal terms only if the training year is complete);
 * self-tuning variants: (a) global factor, trailing 7 days; (b) hour-of-day profile, trailing 14 days. The variant is
   selected per site on the last 8 weeks of the training year using out-of-fold predictions (no test data);
 * split-conformal P10-P90 intervals per predicted-power bin (Mondrian) from out-of-fold residuals of the training year;
 * errors at hourly, daily and monthly resolution (daily/monthly: energy error relative to the mean energy)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "estimation_models.py")).read()
exec(src.split("OUTF = ")[0])
def tune_global(p, yv, valid, win=7):
    use = (p > 0.1) & yv.notna() & valid
    num = yv.where(use, 0).rolling(24 * win, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(24 * win, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def tune_hourly(p, yv, valid, win=14):
    use = (p > 0.05) & yv.notna() & valid; out = p.copy(); hr = p.index.hour
    for h in np.unique(hr):
        s = hr == h; ps, ys, us = p[s], yv[s], use[s]
        num = ys.where(us, 0).rolling(win, min_periods=4).sum().shift(1); den = ps.where(us, 0).rolling(win, min_periods=4).sum().shift(1)
        out[s] = ps * (num / den).clip(0.7, 1.3).fillna(1.0)
    return out
TUNERS = {"global 7 d": tune_global, "hour-of-day 14 d": tune_hourly}
BINS = [0, 0.1, 0.3, 0.5, 0.7, 2]
def err(p, y):
    e = (p - y).dropna(); return float(np.sqrt((e ** 2).mean()) * 100), float(e.abs().mean() * 100)
def agg_err(p, y, freq):
    d = pd.DataFrame({"p": p, "y": y}).dropna(); g = d.groupby(d.index.to_period(freq)); n = g.size()
    D = g.sum()[n >= (8 if freq == "D" else 150)]
    return float(np.sqrt(((D.p - D.y) ** 2).mean()) / D.y.mean() * 100), float((D.p - D.y).abs().mean() / D.y.mean() * 100)
rows = []; PRED = {}; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    W, sites, y = d["W"], d["sites"], d["y"]
    F = addcal(feats(W, sites)); tr = mask(F, y, d["train"]); te = mask(F, y, d["test"]); allok = mask(F, y, (d["train"][0], d["test"][1]))
    if tr.sum() < 300 or te.sum() < 300: continue
    if F.index[tr].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0
    idx_tr = np.where(tr)[0]; folds = np.array_split(idx_tr, 4); oof = {m: np.full(len(F), np.nan) for m in MODELS}
    for f in folds:
        trf = tr.copy(); trf[f] = False
        for m, (k, c, mk) in MODELS.items(): oof[m][f] = np.clip(fitpred(k, c, mk, F[trf], y[trf], F.iloc[f]), 0, 1.2)
    A = np.column_stack([oof[m][idx_tr] for m in MODELS]); yv = y.values[idx_tr].astype(float); ok = np.isfinite(A).all(1) & np.isfinite(yv)
    w, _ = nnls(A[ok], yv[ok]); w = w / w.sum() if w.sum() > 0 else np.ones(len(MODELS)) / len(MODELS)
    p_oof = pd.Series(np.nan, index=F.index); p_oof[tr] = (A @ w)
    P = {m: None for m in MODELS}; pt = pd.Series(np.nan, index=F.index)
    for wi, (m, (k, c, mk)) in zip(w, MODELS.items()):
        if wi <= 0: continue
        pt[allok] = np.nan_to_num(pt[allok]) + wi * np.clip(fitpred(k, c, mk, F[tr], y[tr], F[allok]), 0, 1.2)
    pt = pt.clip(0, 1.2)
    # selection of the self-tuning variant on the last 8 weeks of the training year (out-of-fold predictions)
    tz = F.index.tz; tr_end = pd.Timestamp(d["train"][1], tz=tz) + pd.Timedelta(days=1)
    val = pd.Series(tr & (F.index >= tr_end - pd.Timedelta(days=56)), index=F.index); vtr = pd.Series(tr, index=F.index)
    sc = {n: err(f(p_oof, y, vtr)[val], y[val])[0] for n, f in TUNERS.items()}; best = min(sc, key=sc.get)
    # the test-period predictions are tuned with the history of the training year (static predictions) and test period
    hist = p_oof.where(tr, pt)
    tuned = {n: f(hist, y, pd.Series(allok, index=F.index)) for n, f in TUNERS.items()}
    # split-conformal intervals from out-of-fold residuals of the training year, per predicted-power bin
    res = (y - p_oof)[tr]; bins = pd.cut(p_oof[tr], BINS, labels=False, include_lowest=True)
    q = {b: (res[bins == b].quantile(0.1), res[bins == b].quantile(0.9)) for b in range(len(BINS) - 1) if (bins == b).sum() >= 30}
    main = tuned[best]; bt = pd.cut(main, BINS, labels=False, include_lowest=True)
    lo = main + bt.map(lambda b: q.get(b, (np.nan, np.nan))[0]); hi = main + bt.map(lambda b: q.get(b, (np.nan, np.nan))[1])
    yte = y[te]
    cov = float(((y >= lo) & (y <= hi))[te][lo[te].notna()].mean()); width = float((hi - lo)[te].mean() * 100)
    out = {"static stacked": pt, "self-tuned (global 7 d)": tuned["global 7 d"], "self-tuned (hour-of-day 14 d)": tuned["hour-of-day 14 d"], "main (validation-selected)": main}
    for n, p in out.items():
        r_h, a_h = err(p[te], yte); r_d, a_d = agg_err(p[te], yte, "D"); r_m, a_m = agg_err(p[te], yte, "M")
        rows.append(dict(site=key[0], system=key[1], model=n, tuner=best, nRMSE=r_h, nMAE=a_h, daily_nRMSE=r_d, daily_nMAE=a_d, monthly_nRMSE=r_m, monthly_nMAE=a_m,
                         cov80=cov if n.startswith("main") else np.nan, width80=width if n.startswith("main") else np.nan))
    PRED[key] = pd.DataFrame({"y": y, "static": pt, "main": main, "lo": lo, "hi": hi, "y_phys": F.y_phys, "test": te, "train": tr})
    if i % 5 == 0: print(i, key, best, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(f"{OUT}/estimation_final.csv", index=False)
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/estimation_final.csv", index=False); pd.to_pickle(PRED, f"{OUT}/estimation_final_pred.pkl")
pd.set_option("display.width", 220)
print(r.groupby(["model", "site"])[["nRMSE", "nMAE", "daily_nRMSE", "monthly_nRMSE", "monthly_nMAE", "cov80", "width80"]].median().round(2).to_string())
print(r[r.model.str.startswith("main")].groupby(["site", "tuner"]).size()); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/estimation_models.py
# ====================================================================================================
FILES['pvtwin/estimation_models.py'] = r'''
"""Search for a better main model (hourly power estimation from weather, all 67 systems, 1 year of local data).
Candidates learn the residual y - y_phys on physics + time features (except the black box and MLP, which predict y).
A stacked ensemble combines them with non-negative weights fitted on out-of-fold predictions of the training year
(4 contiguous folds, so no future data leaks into the weights). Every model is also evaluated with the hourly
self-tuning bias correction (trailing 7-day energy ratio)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "noise_fair.py")).read().split("rows = []")[0])
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor
from scipy.optimize import nnls
FULL = GEN_FEATS + ["hs", "hc", "ds", "dc"]
def addcal(F):
    F = F.copy(); d = F.index.dayofyear; F["ds"] = np.sin(2 * np.pi * d / 365.25); F["dc"] = np.cos(2 * np.pi * d / 365.25); return F
LGB = dict(n_estimators=600, learning_rate=0.04, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1, n_jobs=2)
MODELS = {
 "Hybrid (physics features)": ("res", GEN_FEATS, lambda: lgb.LGBMRegressor(**LGB)),
 "Hybrid + time (LightGBM)": ("res", FULL, lambda: lgb.LGBMRegressor(**LGB)),
 "Hybrid + time (CatBoost)": ("res", FULL, lambda: CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, loss_function="RMSE", verbose=0, random_seed=42, thread_count=2)),
 "Hybrid + time (XGBoost)": ("res", FULL, lambda: xgb.XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42)),
 "Hybrid + time (Extra Trees)": ("res", FULL, lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.7, n_jobs=2, random_state=42)),
 "Black box (LightGBM)": ("dir", BB, lambda: lgb.LGBMRegressor(**LGB)),
 "MLP (physics + time)": ("dir", FULL, lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42))),
}
def fitpred(kind, cols, mk, Ftr, ytr, Fte):
    X, Xt = Ftr[cols].fillna(0) if kind == "dir" else Ftr[cols], Fte[cols].fillna(0) if kind == "dir" else Fte[cols]
    m = mk().fit(X, (ytr - Ftr.y_phys) if kind == "res" else ytr)
    p = m.predict(Xt); return np.asarray(p) + (Fte.y_phys.values if kind == "res" else 0)
def bias_tune(p, yv, valid):
    use = (p > 0.1) & yv.notna() & valid
    num = yv.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
OUTF = f"{OUT}/estimation_models.csv"
rows = pd.read_csv(OUTF).to_dict("records") if os.path.exists(OUTF) else []; done = {(r["site"], r["system"]) for r in rows}; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if key in done: continue
    W, sites, y = d["W"], d["sites"], d["y"]
    F = addcal(feats(W, sites)); tr = mask(F, y, d["train"]); te = mask(F, y, d["test"]); allok = mask(F, y, (d["train"][0], d["test"][1]))
    if tr.sum() < 300 or te.sum() < 300: continue
    if F.index[tr].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0      # seasonal terms only if the training data cover a full year
    # out-of-fold predictions on the training year for the stacking weights
    idx_tr = np.where(tr)[0]; folds = np.array_split(idx_tr, 4); oof = {m: np.full(len(F), np.nan) for m in MODELS}
    for f in folds:
        trf = tr.copy(); trf[f] = False
        for m, (k, c, mk) in MODELS.items(): oof[m][f] = np.clip(fitpred(k, c, mk, F[trf], y[trf], F.iloc[f]), 0, 1.2)
    A = np.column_stack([oof[m][idx_tr] for m in MODELS]); yv = y.values[idx_tr].astype(float); ok = np.isfinite(A).all(1) & np.isfinite(yv)
    wts, _ = nnls(A[ok], yv[ok]); wts = wts / wts.sum() if wts.sum() > 0 else np.ones(len(MODELS)) / len(MODELS)
    P = {}
    for m, (k, c, mk) in MODELS.items():
        p = pd.Series(np.nan, index=F.index); p[allok] = np.clip(fitpred(k, c, mk, F[tr], y[tr], F[allok]), 0, 1.2); P[m] = p
    P["Mean ensemble (all)"] = sum(P[m] for m in MODELS) / len(MODELS)
    P["Stacked ensemble"] = sum(w * P[m] for w, m in zip(wts, MODELS))
    valid = pd.Series(allok, index=F.index); yte = y[te]
    for m in list(P):
        for tune in (False, True):
            p = bias_tune(P[m], y, valid) if tune else P[m]
            e = (p[te].clip(0, 1.2) - yte).dropna()
            rows.append(dict(site=key[0], system=key[1], model=m, self_tuning=tune, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), nMAE=float(e.abs().mean() * 100),
                             weights=";".join(f"{w:.2f}" for w in wts) if m == "Stacked ensemble" else ""))
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
r = pd.DataFrame(rows); r.to_csv(OUTF, index=False)
pd.set_option("display.width", 220)
print(r.groupby(["model", "self_tuning", "site"]).nRMSE.median().unstack("site").round(2).to_string())
print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/estimation_v10_merge.py
# ====================================================================================================
FILES['pvtwin/estimation_v10_merge.py'] = r'''
"""Merges the forward-chained validation scores (estimation_v10b workers) with the test scores of the same design
(estimation_models.csv) and builds the main predictions: stacked ensemble (static, from estimation_final_pred.pkl)
with the global 7-day self-tuning started at the beginning of the test period (no tuning history from the training year).
Outputs estimation_v10.csv and estimation_v10_pred.pkl (columns y, static, main, test, train, oof [= validation-fold
prediction of the stack, used only for the alert threshold])."""
import os, glob, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); G = "paper_out/generic"
V = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{G}/estimation_v10val_*.csv")) if not f.endswith("_pred.pkl")], ignore_index=True).drop_duplicates(["site", "system", "model", "self_tuning"])
VP = {}
for f in sorted(glob.glob(f"{G}/estimation_v10val_*_pred.pkl")): VP.update(pd.read_pickle(f))
T = pd.read_csv(f"{G}/estimation_models.csv")
def tune(p, yv):
    use = (p > 0.1) & yv.notna()
    num = yv.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def agg(p, y, f, nmin):
    D = pd.DataFrame({"p": p, "y": y}).dropna(); g = D.groupby(D.index.to_period(f)); n = g.size(); S = g.sum()[n >= nmin]
    return float((S.p - S.y).abs().mean() / S.y.mean() * 100) if len(S) else np.nan
P = pd.read_pickle(f"{G}/estimation_final_pred.pkl"); OUTP = {}; extra = []
for key, D in P.items():
    te = D.test.astype(bool); stat = D.static.where(te)
    main = tune(stat, D.y)
    oof = VP[key]["val_stack"].reindex(D.index) if key in VP else pd.Series(np.nan, index=D.index)
    OUTP[key] = pd.DataFrame({"y": D.y, "static": D.static, "main": main.where(te), "test": te, "train": D.train.astype(bool), "oof": oof, "y_phys": D.y_phys})
    for tuned, p in ((False, stat), (True, main)):
        e = (p[te] - D.y[te]).dropna()
        extra.append(dict(site=key[0], system=key[1], model="Stacked ensemble", self_tuning=tuned, nRMSE_main=float(np.sqrt((e ** 2).mean()) * 100), nMAE_main=float(e.abs().mean() * 100),
                          daily_nMAE=agg(p[te], D.y[te], "D", 8), monthly_nMAE=agg(p[te], D.y[te], "M", 150)))
pd.to_pickle(OUTP, f"{G}/estimation_v10_pred.pkl")
M = V.merge(T[["site", "system", "model", "self_tuning", "nRMSE", "nMAE"]], on=["site", "system", "model", "self_tuning"], how="left")
M = M.merge(pd.DataFrame(extra), on=["site", "system", "model", "self_tuning"], how="left")
st = M.model == "Stacked ensemble"; M.loc[st, "nRMSE"] = M.loc[st, "nRMSE_main"]; M.loc[st, "nMAE"] = M.loc[st, "nMAE_main"]
M.drop(columns=["nRMSE_main", "nMAE_main"]).to_csv(f"{G}/estimation_v10.csv", index=False)
pd.set_option("display.width", 220)
print(M.groupby(["model", "self_tuning", "site"])[["val_nRMSE", "nRMSE"]].median().unstack("site").round(2).to_string())
print(M[st].groupby(["self_tuning", "site"])[["nRMSE", "nMAE", "daily_nMAE", "monthly_nMAE"]].median().round(2).to_string())
'''

# ====================================================================================================
# pvtwin/estimation_v10b.py
# ====================================================================================================
FILES['pvtwin/estimation_v10b.py'] = r'''
"""model choice on a forward-chained validation fold and the main predictions (B5).
Validation design (inside the training year only, no test data): the training hours are split into four contiguous
quarters Q1..Q4. Every candidate learner is trained on Q1-Q3 and predicts Q4 (the validation fold). The stack's
weights are fitted by non-negative least squares on Q3 predictions of learners trained on Q1-Q2 (forward-chained, so the
weights never see Q4) and applied to the Q4 predictions. Self-tuned validation scores use the Q3 predictions as the
tuning history. Test scores of every learner come from the same design trained on the full training year
(estimation_models.csv); the main model's test predictions (stacked ensemble, global 7-day self-tuning, started at the
beginning of the test period) are derived from estimation_final_pred.pkl.
START/END/TAG environment variables split the systems over workers."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "estimation_models.py")).read(); exec(src.split("OUTF = ")[0])
def tune_global(p, yv, valid, win=7):
    use = (p > 0.1) & yv.notna() & valid
    num = yv.where(use, 0).rolling(24 * win, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(24 * win, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def err(p, y):
    e = (p - y).dropna(); return float(np.sqrt((e ** 2).mean()) * 100), float(e.abs().mean() * 100)
START = int(os.environ.get("START", "0")); END = int(os.environ.get("END", "999")); TAG = os.environ.get("TAG", "all")
OUTF = f"{OUT}/estimation_v10val_{TAG}.csv"; rows = []; VP = {}; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if i < START or i >= END: continue
    W, sites, y = d["W"], d["sites"], d["y"]
    F = addcal(feats(W, sites)); tr = mask(F, y, d["train"]); te = mask(F, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    if F.index[tr].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0
    q = np.array_split(np.where(tr)[0], 4)
    def sel(ix): m = np.zeros(len(F), bool); m[ix] = True; return m
    m12, m123, m3, m4 = sel(np.r_[q[0], q[1]]), sel(np.r_[q[0], q[1], q[2]]), sel(q[2]), sel(q[3])
    P3, P4 = {}, {}
    for m, (k, c, mk) in MODELS.items():
        P3[m] = pd.Series(np.clip(fitpred(k, c, mk, F[m12], y[m12], F[m3]), 0, 1.2), index=F.index[m3])
        P4[m] = pd.Series(np.clip(fitpred(k, c, mk, F[m123], y[m123], F[m4]), 0, 1.2), index=F.index[m4])
    A3 = np.column_stack([P3[m].values for m in MODELS]); y3 = y[m3].values.astype(float); ok = np.isfinite(A3).all(1) & np.isfinite(y3)
    w, _ = nnls(A3[ok], y3[ok]); w = w / w.sum() if w.sum() > 0 else np.ones(len(MODELS)) / len(MODELS)
    P3["Mean ensemble (all)"] = sum(P3[m] for m in MODELS) / len(MODELS); P4["Mean ensemble (all)"] = sum(P4[m] for m in MODELS) / len(MODELS)
    P3["Stacked ensemble"] = sum(wi * P3[m] for wi, m in zip(w, MODELS)); P4["Stacked ensemble"] = sum(wi * P4[m] for wi, m in zip(w, MODELS))
    y4 = y[m4]
    for m in P4:
        s_ = pd.concat([P3[m], P4[m]]).sort_index(); tuned = tune_global(s_, y.reindex(s_.index), pd.Series(True, index=s_.index)).reindex(P4[m].index)
        r0, a0 = err(P4[m], y4); r1, a1 = err(tuned, y4)
        rows += [dict(site=key[0], system=key[1], model=m, self_tuning=False, val_nRMSE=r0, val_nMAE=a0), dict(site=key[0], system=key[1], model=m, self_tuning=True, val_nRMSE=r1, val_nMAE=a1)]
    VP[key] = pd.DataFrame({"val_stack": P4["Stacked ensemble"].reindex(F.index), "val_stack_q3": P3["Stacked ensemble"].reindex(F.index)})
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False); pd.to_pickle(VP, f"{OUT}/estimation_v10val_{TAG}_pred.pkl")
print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/et_main_v10.py
# ====================================================================================================
FILES['pvtwin/et_main_v10.py'] = r'''
"""main model predictions: physics-residual Extra Trees (selected on the forward-chained validation fold), trained on
the training year; global 7-day self-tuning started at the beginning of the test period. Also its validation-fold (Q4)
prediction, used only for the alert threshold. Output: estimation_v10_pred.pkl and the 'Main (Extra Trees)' rows of
estimation_v10_main.csv (hourly, daily, monthly errors)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "estimation_models.py")).read(); exec(src.split("OUTF = ")[0])
k_, c_, mk_ = MODELS["Hybrid + time (Extra Trees)"]
def tune(p, yv):
    use = (p > 0.1) & yv.notna()
    num = yv.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def agg(p, y, f, nmin):
    D = pd.DataFrame({"p": p, "y": y}).dropna(); g = D.groupby(D.index.to_period(f)); n = g.size(); S = g.sum()[n >= nmin]
    return float((S.p - S.y).abs().mean() / S.y.mean() * 100) if len(S) else np.nan
PRED = {}; rows = []; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    W, sites, y = d["W"], d["sites"], d["y"]
    F = addcal(feats(W, sites)); tr = mask(F, y, d["train"]); te = mask(F, y, d["test"]); allok = mask(F, y, (d["train"][0], d["test"][1]))
    if tr.sum() < 300 or te.sum() < 300: continue
    if F.index[tr].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0
    p = pd.Series(np.nan, index=F.index); p[allok] = np.clip(fitpred(k_, c_, mk_, F[tr], y[tr], F[allok]), 0, 1.2)
    q = np.array_split(np.where(tr)[0], 4); m123 = np.zeros(len(F), bool); m123[np.r_[q[0], q[1], q[2]]] = True; m4 = np.zeros(len(F), bool); m4[q[3]] = True
    v = pd.Series(np.nan, index=F.index); v[m4] = np.clip(fitpred(k_, c_, mk_, F[m123], y[m123], F[m4]), 0, 1.2)
    tes = pd.Series(te, index=F.index); stat = p.where(tes); main = tune(stat, y).where(tes)
    PRED[key] = pd.DataFrame({"y": y, "static": p, "main": main, "test": tes, "train": pd.Series(tr, index=F.index), "oof": v, "y_phys": F.y_phys})
    for tuned, pp in ((False, stat), (True, main)):
        e = (pp[te] - y[te]).dropna()
        rows.append(dict(site=key[0], system=key[1], model="Main (Extra Trees)", self_tuning=tuned, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), nMAE=float(e.abs().mean() * 100),
                         daily_nMAE=agg(pp[te], y[te], "D", 8), monthly_nMAE=agg(pp[te], y[te], "M", 150)))
    print(i, key, round(time.time() - t0), flush=True)
pd.to_pickle(PRED, f"{OUT}/estimation_v10_pred.pkl"); R = pd.DataFrame(rows); R.to_csv(f"{OUT}/estimation_v10_main.csv", index=False)
print(R.groupby(["self_tuning", "site"])[["nRMSE", "nMAE", "daily_nMAE", "monthly_nMAE"]].median().round(2).to_string())
'''

# ====================================================================================================
# pvtwin/exclusion_v10.py
# ====================================================================================================
FILES['pvtwin/exclusion_v10.py'] = r'''
"""exclusion manifest.
Recomputes the power-GHI correlation on the TRAINING period only (HKUST May 2021-Apr 2022, BR-PVGen Mar-Dec 2024) and
lists every system with its inclusion status and reason(s), comparing with the full-record criterion used before."""
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows = []
# HKUST
meta = pd.read_csv("hkust_work/stations.csv").set_index("id"); aud = pd.read_csv("hkust_work/out/station_audit.csv").set_index("id")
P = pd.read_pickle("hkust_work/out/power_hourly.pkl"); wh = pd.read_pickle("hkust_work/out/weather_hourly.pkl")
TR, TE = ("2021-05-01", "2022-04-30"), ("2022-05-01", "2023-01-31")
for sid, r in meta.iterrows():
    reasons = []
    if "Mixed" in str(r.azimuth) or "Mixed" in str(r.tilt): reasons.append("mixed orientation")
    if "Flexible" in sid: reasons.append("flexible modules")
    p = P[sid] if sid in P else pd.Series(dtype=float)
    c_tr = float(p[TR[0]:TR[1]].corr(wh.ghi[TR[0]:TR[1]])) if len(p) else np.nan
    if not np.isfinite(c_tr): reasons.append("no data in training period")
    elif c_tr < 0.85: reasons.append("corr<0.85 (training)")
    n_tr = int(p[TR[0]:TR[1]].notna().sum()) if len(p) else 0; n_te = int(p[TE[0]:TE[1]].notna().sum()) if len(p) else 0
    if n_tr < 2000 or n_te < 2000: reasons.append("<2000 valid hours")
    rows.append(dict(site="HKUST", id=sid, corr_full=float(aud.loc[sid].corr_ghi) if sid in aud.index else np.nan, corr_train=c_tr,
                     hours_train=n_tr, hours_test=n_te, included=len(reasons) == 0, reasons="; ".join(reasons)))
# BR-PVGen
br = pd.read_pickle("brpv_work/out/brpv_hourly.pkl"); ba = pd.read_csv("brpv_work/out/plant_audit.csv").set_index("id")
TRb = ("2024-03-01", "2024-12-31")
for pid in ba.index:
    reasons = []
    if pid not in br["P"] or pid not in br["W"]: reasons.append("no data"); c_tr = np.nan; vh = 0; ntr = 0
    else:
        p = br["P"][pid]; g = br["W"][pid].ghi; c_tr = float(p[TRb[0]:TRb[1]].corr(g[TRb[0]:TRb[1]])); vh = int(ba.loc[pid].valid_hours)
        wt = br["W"][pid][TRb[0]:TRb[1]]; ntr = int((p[TRb[0]:TRb[1]].notna() & wt.ghi.notna() & (wt.ghi > 0)).sum())
    if not np.isfinite(c_tr): reasons.append("no data in training period")
    elif c_tr < 0.85: reasons.append("corr<0.85 (training)")
    if vh < 3000: reasons.append("<3000 valid hours")
    rows.append(dict(site="BR-PVGen", id=pid, corr_full=float(ba.loc[pid].corr_ghi), corr_train=c_tr, hours_train=ntr if pid in br["P"] else 0, hours_test=np.nan,
                     included=len(reasons) == 0, reasons="; ".join(reasons)))
M = pd.DataFrame(rows)
used = pd.read_csv("paper_out/generic/estimation_final.csv")[["site", "system"]].drop_duplicates()
U = set(zip(used.site.replace({"BR-PVGen": "BR-PVGen"}), used.system))
print(used.site.value_counts().to_dict())
for j, r in M.iterrows():
    if r.included and (r.site, r.id) not in U:
        M.loc[j, "included"] = False; M.loc[j, "reasons"] = "<300 usable daylight hours in training or test"
M.to_csv("paper_out/generic/exclusion_manifest.csv", index=False); pd.set_option("display.width", 220)
for s_, g in M.groupby("site"):
    sname = {"HKUST": "HKUST", "BR-PVGen": [x for x in used.site.unique() if x.startswith("BR")][0]}[s_]
    inc = set(g[g.included].id); usedset = set(used[used.site == sname].system)
    print(s_, "included by training-only rule:", len(inc), "used in paper:", len(usedset), "only rule:", sorted(inc - usedset), "only paper:", sorted(usedset - inc))
    print(g[g.reasons.str.contains("corr<")][["id", "corr_full", "corr_train", "reasons"]].round(3).to_string())
'''

# ====================================================================================================
# pvtwin/experiment_cross3.py
# ====================================================================================================
FILES['pvtwin/experiment_cross3.py'] = r'''
"""Location-agnostic evaluation on three climates (hourly, GHI + air temperature as the common inputs):
DKASC (hot desert, Australia), HKUST (humid subtropical urban rooftops, Hong Kong), BR-PVGen (tropical/subtropical plants, Brazil).
Methods: physics only | local hybrid | same-site transfer (leave-one-system-out) | unseen-site zero-shot (leave-one-site-out)
| unseen site + 2 or 8 weeks of local data.
env WEATHER_SOURCE=onsite|openmeteo (openmeteo replaces DKASC and HKUST weather with Open-Meteo archive data)."""
import os, sys, json, warnings, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); SOLAR = os.path.dirname(HERE)
sys.path.insert(0, HERE); os.chdir(SOLAR)
import pvlib
from pvtwin import Site, physics_features, HybridModel, GEN_FEATS
t0 = time.time()
OUT = "paper_out/generic"; os.makedirs(OUT, exist_ok=True)
SRC = os.environ.get("WEATHER_SOURCE", "onsite")
SYS = {}

def combine(frames):
    if len(frames) == 1: return frames[0]
    out = frames[0].copy()
    for c in ["y_phys", "poa_k", "tcell", "cos_aoi"]: out[c] = sum(f[c] for f in frames) / len(frames)
    return out

def to_hourly(s, tz, minc):
    """hourly means on UTC hour boundaries (like online weather APIs), stamped at mid-interval, returned in local time"""
    u = s.tz_convert("UTC"); n = u.resample("1h").count(); h = u.resample("1h").mean().where(n >= minc)
    h.index = (h.index + pd.Timedelta(minutes=30)).tz_convert(tz); return h

# ---------------------------------------------------------------- DKASC
src = open("dkasc_pv_pipeline.py").read()
exec(compile(src.split("# ## 5. Task A")[0], "pipeline_head", "exec"))
TZD = "Australia/Darwin"; idx = df.index.tz_localize(TZD)
wd = pd.DataFrame({"ghi": df[W + "Global_Horizontal_Radiation"].values, "temp": df[W + "Weather_Temperature_Celsius"].values}, index=idx)
wdh = pd.DataFrame({c: to_hourly(wd[c], TZD, 10) for c in wd})
if SRC in ("openmeteo", "nasa"): wdh = pd.read_pickle(f"{OUT}/{SRC}_dkasc.pkl").tz_convert(TZD).reindex(wdh.index)[["ghi", "temp", "wind"]]
for lab, (col, kwp, tech, trk) in {"A1": ("78_DKA_M11_3_Phase_Active_Power", 26.52, "mono-Si", "dual"),
                                   "A2": ("93_DKA_M4_A_Phase_Active_Power", 6.00, "a-Si", "fixed"),
                                   "A3": ("61_DKA_M15_A_Phase_Active_Power", 5.40, "CdTe", "fixed"),
                                   "A4": ("63_DKA_M17_A_Phase_Active_Power", 5.28, "poly-Si", "fixed"),
                                   "A5": ("213_DKA_M16_A_Phase_II_Active_Power", 6.05, "poly-Si", "fixed")}.items():
    F = physics_features(wdh, Site(lab, -23.762, 133.875, TZD, kwp, tech, tilt=20, azimuth=0, tracking=trk))
    y = to_hourly(pd.Series((power[col] / kwp).values, index=idx), TZD, 10).reindex(F.index)
    SYS[("DKASC", lab)] = dict(F=F, y=y, train=("2024-01-01", "2024-12-31"), test=("2025-01-01", "2025-12-31"))
print("DKASC", round(time.time() - t0), "s", flush=True)

# ---------------------------------------------------------------- HKUST (sensor step change in Feb 2023 -> stable period only)
TZH = "Asia/Hong_Kong"
whk = pd.read_pickle("hkust_work/out/weather_hourly.pkl"); Phk = pd.read_pickle("hkust_work/out/power_hourly.pkl")
whk.index = whk.index.tz_localize(TZH) + pd.Timedelta(minutes=30); Phk.index = Phk.index.tz_localize(TZH) + pd.Timedelta(minutes=30)
whk = whk[["ghi", "temp", "wind"]]
if SRC in ("openmeteo", "nasa"): whk = pd.read_pickle(f"{OUT}/{SRC}_hkust.pkl").tz_convert(TZH).reindex(whk.index)[["ghi", "temp", "wind"]]
meta = pd.read_csv("hkust_work/stations.csv").set_index("id"); aud = pd.read_csv("hkust_work/out/station_audit.csv").set_index("id")
HK_TR, HK_TE = ("2021-05-01", "2022-04-30"), ("2022-05-01", "2023-01-31")
if SRC in ("openmeteo", "nasa"): HK_TE = ("2022-05-01", "2023-12-31")          # online weather is not affected by the on-site sensor change
for sid, r in meta.iterrows():
    if "Mixed" in str(r.azimuth) or "Mixed" in str(r.tilt) or "Flexible" in sid or aud.loc[sid].corr_ghi < 0.85: continue
    azs = [float(x) for x in str(r.azimuth).replace("deg", "").split("/")]; tls = [float(x) for x in str(r.tilt).replace("deg", "").split("/")]
    if len(tls) == 1: tls = tls * len(azs)
    if len(azs) == 1: azs = azs * len(tls)
    F = combine([physics_features(whk, Site(sid, 22.3363, 114.2634, TZH, float(r.kw), "mono-Si", tilt=t, azimuth=(180 + a) % 360))
                 for t, a in zip(tls, azs)])
    y = Phk[sid].reindex(F.index)
    if y[HK_TR[0]:HK_TR[1]].notna().sum() < 2000 or y[HK_TE[0]:HK_TE[1]].notna().sum() < 2000: continue
    SYS[("HKUST", sid)] = dict(F=F, y=y, train=HK_TR, test=HK_TE)
print("HKUST", round(time.time() - t0), "s", flush=True)

# ---------------------------------------------------------------- BR-PVGen (state-level location; longitude refined from solar noon)
if SRC == "onsite":
    CAP = {"SP": (-23.55, -46.63), "RJ": (-22.91, -43.17), "GO": (-16.68, -49.25), "MG": (-19.92, -43.94),
           "PR": (-25.43, -49.27), "MS": (-20.47, -54.62), "BA": (-12.97, -38.51)}
    br = pd.read_pickle("brpv_work/out/brpv_hourly.pkl"); bm = pd.read_csv("data/raw/BR-PVGen_metadata.csv").set_index("id")
    ba = pd.read_csv("brpv_work/out/plant_audit.csv").set_index("id")
    lon_rows = []
    for pid, r in bm.iterrows():
        if ba.loc[pid].corr_ghi != ba.loc[pid].corr_ghi or ba.loc[pid].corr_ghi < 0.85 or ba.loc[pid].valid_hours < 3000: continue
        lat, lon0 = CAP[r.brazil_federative_unit]
        w = br["W"][pid].copy(); w.index = w.index + pd.Timedelta(minutes=30)
        # solar noon from the GHI centroid of the clearest days -> longitude
        g = w.ghi.dropna(); dsum = g.resample("D").sum(); clear = dsum[dsum > dsum.quantile(.8)].index
        hrs = []
        for d in clear:
            gd = g[d:d + pd.Timedelta(hours=23, minutes=59)]
            if len(gd) >= 10: hrs.append((gd * (gd.index.hour + gd.index.minute / 60)).sum() / gd.sum())
        doy = np.array([d.dayofyear for d in clear[:len(hrs)]])
        eot = pvlib.solarposition.equation_of_time_spencer71(doy) / 60
        lon = float(np.median(15 * (12 - np.array(hrs) - eot)))
        lon_rows.append(dict(id=pid, state=r.brazil_federative_unit, lon_capital=lon0, lon_est=lon))
        trk = "single" if r.structure_type == "TRACKER" else "fixed"
        site = Site(pid, lat, lon, "UTC", float(r.nominal_power_mw) * 1000, "mono-Si", tilt=round(abs(lat)) if trk == "fixed" else 0,
                    azimuth=0, tracking=trk, gamma=-float(r.panel_temperature_coefficient) / 100)
        wb = w[["ghi", "temp", "wind"]].copy(); wb["temp"] = wb["temp"].fillna(25.0)
        F = physics_features(wb, site)
        y = br["P"][pid].copy(); y.index = y.index + pd.Timedelta(minutes=30)
        SYS[("BR-PVGen", pid)] = dict(F=F, y=y.reindex(F.index), train=("2024-03-26", "2024-12-31"), test=("2025-01-01", "2025-06-10"))
    pd.DataFrame(lon_rows).to_csv(f"{OUT}/brpv_longitude.csv", index=False)
    print("BR-PVGen", round(time.time() - t0), "s", flush=True)
print("systems:", pd.Series([k[0] for k in SYS]).value_counts().to_dict(), flush=True)

def mask(d, per):
    F, y = d["F"], d["y"]; a, b = per
    t = (F.index >= pd.Timestamp(a, tz=F.index.tz)) & (F.index < pd.Timestamp(b, tz=F.index.tz) + pd.Timedelta(days=1))
    return t & (F["zenith"] < 85).values & F[["y_phys", "ghi_k", "temp"]].notna().all(axis=1).values & y.notna().values

def pool(keys, max_rows=120000, scaled=False):
    Fs, ys = [], []
    for k in keys:
        d = SYS[k]; m = mask(d, d["train"]); Fs.append(d["F"][m]); ys.append(d["y"][m] / (d["k"] if scaled else 1.0))
    F, y = pd.concat(Fs), pd.concat(ys)
    if len(F) > max_rows:
        i = np.random.default_rng(42).choice(len(F), max_rows, replace=False); F, y = F.iloc[i], y.iloc[i]
    return F, y

def score(p, y):
    e = (p - y).dropna(); yy = y[e.index]
    return float(np.sqrt((e ** 2).mean()) * 100), float(1 - (e ** 2).sum() / ((yy - yy.mean()) ** 2).sum())

sites = sorted({k[0] for k in SYS})
def first_week_scale(d, days=7):
    F, y = d["F"], d["y"]; tr = mask(d, d["train"]); start = F.index[tr].min()
    for dd in (days, 14, 28):
        m = tr & (F.index < start + pd.Timedelta(days=dd)) & (F["kt"] > 0.5).values & (F["zenith"] < 70).values & (F["y_phys"] > 0.1).values
        if m.sum() >= 20: return float(np.median(y[m] / F["y_phys"][m])), dd
    return 1.0, None
for k in list(SYS):
    d = SYS[k]
    if mask(d, d["train"]).sum() < 300 or mask(d, d["test"]).sum() < 300:
        print("drop", k, int(mask(d, d["train"]).sum()), int(mask(d, d["test"]).sum())); SYS.pop(k)
print("systems used:", pd.Series([k[0] for k in SYS]).value_counts().to_dict(), flush=True)
for k in SYS: SYS[k]["k"], SYS[k]["k_days"] = first_week_scale(SYS[k])
LOSO = {s: HybridModel().fit(*pool([k for k in SYS if k[0] != s], scaled=True)) for s in sites}
print("leave-one-site-out models", round(time.time() - t0), "s", flush=True)
rows, preds = [], {}
for k, d in SYS.items():
    site = k[0]; F, y = d["F"], d["y"]
    tr, te = mask(d, d["train"]), mask(d, d["test"])
    if tr.sum() < 300 or te.sum() < 300:
        print("skip", k, int(tr.sum()), int(te.sum()), flush=True); continue
    kk = d["k"]
    res = {"Physics only": HybridModel().predict(F[te]),
           "Physics + 1-wk scale": (kk * HybridModel().predict(F[te])).clip(0, 1.2),
           "Local hybrid": HybridModel().fit(F[tr], y[tr]).predict(F[te])}
    same = [o for o in SYS if o[0] == site and o != k]
    if same: res["Same-site transfer"] = HybridModel().fit(*pool(same, 60000)).predict(F[te])
    zs = LOSO[site]
    res["Unseen site, ML + 1-wk scale"] = (kk * zs.predict(F[te])).clip(0, 1.2)
    start = F.index[tr].min()
    loc = tr & (F.index < start + pd.Timedelta(weeks=8))
    calib = None
    if loc.sum() >= 30:
        ft = HybridModel(n_estimators=150, learning_rate=0.03, min_child_samples=10).fit(F[loc], y[loc], init_model=zs.model)
        res["Unseen site + 8 wk local"] = ft.predict(F[te])
        res["Local 8 wk only"] = HybridModel(min_child_samples=10).fit(F[loc], y[loc]).predict(F[te])
        cm = tr & (F.index >= start + pd.Timedelta(weeks=8)) & (F.index < start + pd.Timedelta(weeks=16))
        if cm.sum() >= 100: calib = (y[cm] - ft.predict(F[cm]))
    for name, p in res.items():
        e, r2 = score(p, y[te]); rows.append(dict(site=site, system=k[1], method=name, nRMSE=e, R2=r2, n=int(te.sum()), k=kk, k_days=d["k_days"]))
    preds[k] = {n: p for n, p in res.items()}; preds[k]["_calib_resid"] = calib
acc = pd.DataFrame(rows); acc.to_csv(f"{OUT}/cross3_accuracy_{SRC}.csv", index=False)
summ = acc.groupby(["site", "method"]).agg(nRMSE=("nRMSE", "median"), q1=("nRMSE", lambda x: x.quantile(.25)), q3=("nRMSE", lambda x: x.quantile(.75)),
                                            R2=("R2", "median"), systems=("system", "nunique"))
summ.round(4).to_csv(f"{OUT}/cross3_summary_{SRC}.csv")
print(summ.round(3).to_string())
pd.to_pickle({"preds": preds, "ys": {k: d["y"] for k, d in SYS.items()}, "kt": {k: d["F"]["kt"] for k, d in SYS.items()},
              "zen": {k: d["F"]["zenith"] for k, d in SYS.items()}, "splits": {k: (d["train"], d["test"]) for k, d in SYS.items()}},
             f"{OUT}/cross3_preds_{SRC}.pkl")
print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/faults_v2.py
# ====================================================================================================
FILES['pvtwin/faults_v2.py'] = r'''
"""Sensor faults v2 (DKASC and HKUST, hourly). Design:
 * the recalibration threshold and window are chosen on a validation period (last 8 weeks of the training year,
   with faults injected there using different random draws), separately per site; "repair only" (no rescaling)
   is one of the candidates;
 * the online reference is the better of Open-Meteo and NASA POWER on training data;
 * fair baselines that receive the online weather as features (LightGBM / MLP + online features);
 * a delayed-reference variant (ratio computed only from data at least 7 days old, as archives lag);
 * an ensemble learner for the twin.
All models are trained on clean data."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "noise_fair.py")).read().split("rows = []")[0])
exec(open(os.path.join(HERE, "v2common.py")).read())
def faults(W, idx, kind, rng):
    X = W.copy(); g = X["ghi"].copy()
    if kind == "bias -15%": g[idx] *= 0.85
    elif kind == "bias +10%": g[idx] *= 1.10
    elif kind == "drift +1%/month": g[idx] *= 1 + 0.01 * (idx - idx[0]).days.values / 30.4
    elif kind == "spikes": s = rng.choice(idx, int(0.02 * len(idx)), replace=False); g[s] *= 3
    elif kind == "stuck":
        days = pd.Index(idx.normalize().unique()); bad = rng.choice(days, max(1, int(0.1 * len(days))), replace=False)
        for dd in bad:
            sel = idx[idx.normalize() == dd]
            if len(sel): g[sel] = g[sel[len(sel) // 3]]
    elif kind == "missing": s = rng.choice(idx, int(0.2 * len(idx)), replace=False); g[s] = np.nan
    X["ghi"] = g; return X
KINDS = ["none", "bias -15%", "bias +10%", "drift +1%/month", "spikes", "stuck", "missing"]
CONFIGS = [("repair only", None, None)] + [(f"thr {int(t*100)}%, {w} d", t, w) for t in (0.03, 0.05, 0.10) for w in (14, 28)]
def repair_recal(Wk, Wo, r0, Ffk_all, thr, win, lag=0):
    gk = Wk["ghi"] / 1000; go = Wo["ghi"] / 1000 * r0
    # implausible reading: more than 25 % AND more than 200 W/m2 above clear sky (robust to low sun and to the hour labelling)
    spike = (Ffk_all.kt > 1.25) & (gk * (1 - 1 / Ffk_all.kt.clip(lower=1e-3)) > 0.2)
    flat = (gk.rolling(3, min_periods=3).std() < 1e-6) & (Ffk_all.cos_zenith > 0.2)
    bad = gk.isna() | spike | flat; gclean = gk.where(~bad)
    if thr is None: corr = pd.Series(1.0, index=gk.index)
    else:
        both = gclean.notna() & go.notna() & (go > 0.05)
        num = gclean.where(both, 0).rolling(24 * win, min_periods=48).sum(); den = go.where(both, 0).rolling(24 * win, min_periods=48).sum()
        rr = (num / den).shift(24 * lag) if lag else num / den
        corr = (1 / rr).where((rr - 1).abs() > thr, 1.0).fillna(1.0)
    gfix = (gclean * corr).where(~bad, go)
    Wf = Wk.copy(); Wf["ghi"] = (gfix * 1000).values; return Wf, bad, corr
OUTF = f"{OUT}/faults_v2.csv"; rows = []
for i, (key, d) in enumerate(SYS.items()):
    if key[0] not in _ONL: continue
    W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
    F0 = feats(W, sites); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    src, Wo, ref = pick_online(key[0], W, tr); r0 = ref["ghi"][0]
    F0 = with_online(F0, Wo); M = fit_all2(F0[tr], y[tr], k, online=True)
    tr_end = pd.Timestamp(d["train"][1], tz=W.index.tz) + pd.Timedelta(days=1)
    val = tr & (F0.index >= tr_end - pd.Timedelta(days=56))
    sub = (F0.index >= tr_end - pd.Timedelta(days=56)) & (F0.index <= pd.Timestamp(d["test"][1], tz=W.index.tz) + pd.Timedelta(days=1))
    for split, msk in [("validation", val), ("test", te)]:
        idx = F0.index[msk]; ysp = y[msk]
        for kind in KINDS:
            seed = (31 if split == "test" else 7031) + i
            Wk = faults(W, idx, kind, np.random.default_rng(seed)) if kind != "none" else W
            Fk = with_online(feats(Wk[sub], sites), Wo[sub]).reindex(F0.index)
            if split == "test":
                for name, f in M.items():
                    G = Fk[msk]; p = pd.Series(np.clip(np.asarray(f(G if "online" in name else G.fillna(0))), 0, 1.2), index=idx)
                    if kind == "missing" and name not in ("Physics + scale", "LightGBM + online features"): p = p.where(G.ghi_k.notna())
                    if kind == "missing" and name == "Physics + scale": p = p.where(G.ghi_k.notna())
                    e = (p - ysp).dropna(); rows.append(dict(site=key[0], system=key[1], split=split, fault=kind, model=name, config="-", lag=0,
                                                             nRMSE=float(np.sqrt((e ** 2).mean()) * 100), coverage=len(e) / len(ysp)))
            Fall = Fk.copy(); Fall.loc[~sub, ["kt", "cos_zenith"]] = np.nan
            for cname, thr, win in CONFIGS:
                for lag in ([0, 7] if split == "test" and thr is not None else [0]):
                    Wf, bad, corr = repair_recal(Wk, Wo, r0, Fall, thr, win, lag)
                    Ff = with_online(feats(Wf[sub], sites), Wo[sub]).reindex(F0.index)[msk]
                    for lname in ("Hybrid (proposed)", "Ensemble (hybrid+LightGBM+MLP)", "LightGBM + online features"):
                        p = pd.Series(np.clip(np.asarray(M[lname](Ff if "online" in lname else Ff.fillna(0))), 0, 1.2), index=idx)
                        e = (p - ysp).dropna()
                        rows.append(dict(site=key[0], system=key[1], split=split, fault=kind, model=f"Twin [{lname}]", config=cname, lag=lag,
                                         nRMSE=float(np.sqrt((e ** 2).mean()) * 100), coverage=len(e) / len(ysp),
                                         repaired=float(bad[msk].mean()), rescaled=float((corr[msk] != 1).mean())))
    print(i, key, src, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
pd.DataFrame(rows).to_csv(OUTF, index=False); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/forecast_dl11.py
# ====================================================================================================
FILES['pvtwin/forecast_dl11.py'] = r'''
"""Deep-learning multi-horizon forecaster (1, 6, 24 h) on the 25-system subset: a transformer encoder reads the last
24 h of measurements (clear-sky indices of power and GHI, power, temperature, sun position); its summary is joined with
the clear-sky expected power and calendar features at each target time, and the network predicts the correction to
smart persistence for all three horizons at once (physics-informed residual learning). Optional NWP features (NWP=1)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
import torch, torch.nn as nn
torch.set_num_threads(2); torch.manual_seed(0)
src = open(os.path.join(HERE, "forecast_v1.py")).read()
exec(src.split("rows = []; t0 = time.time()")[0])
L = 24
SEQ = ["kc", "kg", "y", "temp", "cosz", "hs", "hc"]
class Net(nn.Module):
    def __init__(s, dseq, dtgt, nh=len(H), d=64):
        super().__init__(); s.i = nn.Linear(dseq, d); s.p = nn.Parameter(torch.zeros(1, L, d))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True), 2)
        s.t = nn.Sequential(nn.Linear(d + dtgt, 64), nn.ReLU(), nn.Linear(64, 1)); s.nh = nh
    def forward(s, xs, xt):          # xs: B x L x dseq ; xt: B x nh x dtgt
        z = s.e(s.i(xs) + s.p)[:, -1]; z = z.unsqueeze(1).expand(-1, xt.shape[1], -1)
        return s.t(torch.cat([z, xt], -1)).squeeze(-1)
pick = [k for k in SYS if k[0] == "DKASC"] + sorted([k for k in SYS if k[0] == "HKUST"])[:10] + sorted([k for k in SYS if k[0] == "BR-PVGen"])[:10]
if ONLY: pick = [k for k in pick if k[0] in ONLY.split(",")]
OUTF = f"{OUT}/forecast_dl11{'_nwp' if NWP else ''}.csv"; rows = []; t0 = time.time(); SAVE = {}
TG = ["ycs_T", "cosz_T", "hs_T", "hc_T", "ds_T", "dc_T", "sp", "y_dm1_T", "kc_dm1_T"] + (NFEATS if NWP else [])
for i, key in enumerate(pick):
    d = SYS[key]; W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
    if W.index.freq is None: W = W.asfreq("h"); y = y.reindex(W.index)
    F0 = feats(W, sites); Wc, gcs = clearsky_W(W, sites[0]); Fcs = feats(Wc, sites); Fcs["y_phys"] = k * Fcs.y_phys
    Xh = {h: build(F0, Fcs, y, W, gcs, h, load_nwp(W, sites, k, h) if NWP else None) for h in H}
    ycs = Fcs.y_phys; kc = (y / ycs).where(ycs > 0.05).clip(0, 1.5); kg = (W.ghi / gcs).where(gcs > 50).clip(0, 1.5)
    S = pd.DataFrame({"kc": kc.fillna(0), "kg": kg.fillna(0), "y": y.fillna(0), "temp": W.temp.ffill().fillna(20) / 40, "cosz": F0.cos_zenith, "hs": F0.hs, "hc": F0.hc}).values.astype(np.float32)
    tz = F0.index.tz; T0, T1 = pd.Timestamp(d["train"][0], tz=tz), pd.Timestamp(d["train"][1], tz=tz) + pd.Timedelta(days=1)
    E0, E1 = pd.Timestamp(d["test"][0], tz=tz), pd.Timestamp(d["test"][1], tz=tz) + pd.Timedelta(days=1)
    idx = F0.index; pos = np.arange(len(idx))
    ok_all = np.ones(len(idx), bool); okh = {}
    for h in H:
        X = Xh[h]; okh[h] = (X.target.notna() & (X.zen_T < 85) & X.ycs_T.notna() & X.kc_last.notna()).values
    anyok = np.any(np.stack([okh[h] for h in H]), axis=0) & (pos >= L)
    trm = anyok & (idx >= T0) & (idx + pd.Timedelta(hours=24) < T1); tem = anyok & (idx >= E0) & (idx < E1)
    if trm.sum() < 300 or tem.sum() < 300: continue
    tgt = np.stack([Xh[h][TG].values for h in H], 1).astype(np.float32)              # N x 3 x dtgt
    mu = np.nanmean(tgt[trm], axis=0, keepdims=True); sdv = np.nanstd(tgt[trm], axis=0, keepdims=True) + 1e-6
    tgtn = np.nan_to_num((tgt - mu) / sdv)
    Y = np.stack([Xh[h].target.values for h in H], 1).astype(np.float32); SP = np.stack([Xh[h].sp.values for h in H], 1).astype(np.float32)
    M = np.stack([okh[h] for h in H], 1)
    R = np.nan_to_num(Y - np.nan_to_num(SP)); Mf = M.astype(np.float32)
    def seq(p): return np.stack([S[p - (L - 1) + j] for j in range(L)], 1)
    ptr = pos[trm]; rng = np.random.default_rng(0); perm = rng.permutation(len(ptr)); v = ptr[perm[: len(ptr) // 10]]; t = ptr[perm[len(ptr) // 10:]]
    net = Net(S.shape[1], tgtn.shape[2]); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    def batch(p): return torch.tensor(seq(p)), torch.tensor(tgtn[p]), torch.tensor(R[p]), torch.tensor(Mf[p])
    def loss(p):
        xs, xt, r, m = batch(p); out = net(xs, xt); return ((out - r) ** 2 * m).sum() / m.sum().clamp(min=1)
    best, bs, wait = 1e9, None, 0
    for ep in range(60):
        net.train()
        for b in np.array_split(rng.permutation(t), max(1, len(t) // 256)):
            opt.zero_grad(); l = loss(b); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = float(loss(v))
        sch.step(vl)
        if vl < best - 1e-7: best, bs, wait = vl, {kk: x.clone() for kk, x in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 8: break
    net.load_state_dict(bs); net.eval()
    pte = pos[tem]
    with torch.no_grad(): out = np.concatenate([net(torch.tensor(seq(b)), torch.tensor(tgtn[b])).numpy() for b in np.array_split(pte, max(1, len(pte) // 2048))])
    for j, h in enumerate(H):
        sel = M[pte, j] & (idx[pte] >= E0)
        p = np.clip(SP[pte, j] + out[:, j], 0, 1.2)[sel]; e = p - Y[pte, j][sel]
        SAVE[(key[0], key[1], h)] = pd.Series(p, index=idx[pte][sel])
        rows.append(dict(site=key[0], system=key[1], h=h, model="Transformer (physics-informed)", nRMSE=float(np.sqrt(np.nanmean(e ** 2)) * 100), nMAE=float(np.nanmean(np.abs(e)) * 100), n=int(sel.sum()), epochs=ep + 1))
    print(i, key, ep + 1, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
pd.DataFrame(rows).to_csv(OUTF, index=False); pd.to_pickle(SAVE, OUTF.replace('.csv', '_pred.pkl')); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/forecast_v1.py
# ====================================================================================================
FILES['pvtwin/forecast_v1.py'] = r'''
"""Multi-horizon PV power forecasting (1 h, 6 h, 24 h ahead) on all 67 systems, hourly.
Issue time t: everything measured up to t is known (power, on-site GHI and temperature). Target: y(t+h).
Optional NWP (env NWP=1, DKASC only): Open-Meteo forecasts issued before t (previous_day0 for h=1,6; previous_day1 for h=24)
are passed through the physics core to give the NWP-based expected power at t+h.
Models: smart persistence (clear-sky-index persistence), day-ahead persistence, physics-informed LightGBM, MLP,
ensemble, and an online-updated (monthly retrained, expanding window) LightGBM.
"""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "noise_fair.py")).read().split("rows = []")[0])
import pvlib
H = [1, 6, 24]
LGF = dict(n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
NWP = os.environ.get("NWP") == "1"; ONLY = os.environ.get("SITES")
OUTF = f"{OUT}/forecast_v1{'_nwp' if NWP else ''}.csv"
def clearsky_W(W, site):
    loc = pvlib.location.Location(site.lat, site.lon, tz=site.tz, altitude=site.altitude)
    cs = loc.get_clearsky(W.index, model="ineichen"); Wc = W.copy(); Wc["ghi"] = cs["ghi"].values; return Wc, cs["ghi"]
def build(F0, Fcs, y, W, ghi_cs, h, nwp=None):
    """Rows indexed by issue time t; target y(t+h)."""
    ycs = Fcs.y_phys
    kc = (y / ycs).where(ycs > 0.05).clip(0, 1.5)
    kg = (W.ghi / ghi_cs).where(ghi_cs > 50).clip(0, 1.5)
    X = pd.DataFrame(index=F0.index)
    X["kc_last"] = kc.ffill(limit=14); X["kc_l1"] = kc.shift(1); X["kc_l2"] = kc.shift(2); X["kc_m3"] = kc.rolling(3, min_periods=1).mean()
    X["kg_last"] = kg.ffill(limit=14); X["kg_m3"] = kg.rolling(3, min_periods=1).mean(); X["kc_var"] = kc.rolling(4, min_periods=2).std()
    X["y_t"] = y; X["temp_t"] = W.temp
    sh = lambda s: s.shift(-h)
    X["ycs_T"] = sh(ycs); X["cosz_T"] = sh(F0.cos_zenith); X["hs_T"] = sh(F0.hs); X["hc_T"] = sh(F0.hc)
    doy = F0.index.dayofyear; X["ds_T"] = sh(pd.Series(np.sin(2 * np.pi * doy / 365.25), index=F0.index)); X["dc_T"] = sh(pd.Series(np.cos(2 * np.pi * doy / 365.25), index=F0.index))
    X["y_dm1_T"] = y.shift(24 - h)          # same hour on the previous day (known at t for h <= 24)
    X["kc_dm1_T"] = kc.shift(24 - h)
    X["sp"] = (X.kc_last * X.ycs_T).clip(0, 1.2)
    if nwp is not None:
        for m in ("bm", "ec"): X[f"ynwp_{m}_T"] = sh(nwp[f"y_{m}"]); X[f"knwp_{m}_T"] = sh(nwp[f"k_{m}"]); X[f"cc_{m}_T"] = sh(nwp[f"cc_{m}"])
        X["ynwp_T"] = sh(nwp["y"])
    X["target"] = sh(y); X["zen_T"] = sh(F0.zenith)
    return X
FEATS = ["kc_last", "kc_l1", "kc_l2", "kc_m3", "kg_last", "kg_m3", "kc_var", "y_t", "temp_t", "ycs_T", "cosz_T", "hs_T", "hc_T", "ds_T", "dc_T", "y_dm1_T", "kc_dm1_T", "sp"]
NFEATS = ["ynwp_T", "ynwp_bm_T", "knwp_bm_T", "cc_bm_T", "ynwp_ec_T", "knwp_ec_T", "cc_ec_T"]
NWP_FILES = {"bm": "data/raw/open-meteo-23.80S133.86E558m_3.csv", "ec": "data/raw/open-meteo-23.75S134.00E558m.csv"}
def _read_om(path, tz):
    df = pd.read_csv(path, skiprows=3); df.columns = [c.split(" (")[0] for c in df.columns]
    df.index = pd.to_datetime(df.time).dt.tz_localize("UTC") - pd.Timedelta(minutes=30); return df.drop(columns="time").tz_convert(tz)
_NWPC = {}
def load_nwp(W, sites, k, h):
    """Strictly causal NWP: for h = 1 and 6 h the run issued the previous day (previous_day1, >= 23 h before issue);
    for h = 24 h the run issued two days before (previous_day2). Forecast GHI (+ forecast temperature where available)
    goes through the physics core. Two models: best match (bm) and ECMWF IFS 0.25 deg (ec)."""
    out = {}
    _, gcs = clearsky_W(W, sites[0])
    for m, path in NWP_FILES.items():
        key = (path, str(W.index.tz))
        if key not in _NWPC: _NWPC[key] = _read_om(path, W.index.tz)
        df = _NWPC[key].reindex(W.index)
        suf = "_previous_day2" if h == 24 else "_previous_day1"
        Wn = pd.DataFrame({"ghi": df["shortwave_radiation" + suf], "dhi": df["diffuse_radiation_previous_day1"] if h < 24 else np.nan,
                           "temp": df["temperature_2m_previous_day1"] if h < 24 else W.temp.shift(24), "wind": df["wind_speed_10m_previous_day1"] / 3.6 if h < 24 else 1.0}, index=W.index)
        Fn = feats(Wn, sites)
        out[f"y_{m}"] = k * Fn.y_phys; out[f"k_{m}"] = (Wn.ghi / gcs).where(gcs > 50).clip(0, 1.5)
        out[f"cc_{m}"] = df["cloud_cover_previous_day1"] / 100 if h < 24 else pd.Series(np.nan, index=W.index)
    out["y"] = pd.concat([out["y_bm"], out["y_ec"]], axis=1).mean(axis=1)
    return out
def lgbfit(X, y, w=None): return lgb.LGBMRegressor(**LGF).fit(X, y, sample_weight=w)
def mlpfit(X, y): return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)).fit(X.fillna(0), y)
rows = []; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if ONLY and key[0] not in ONLY.split(","): continue
    W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
    if W.index.freq is None: W = W.asfreq("h"); y = y.reindex(W.index)
    F0 = feats(W, sites); Wc, gcs = clearsky_W(W, sites[0]); Fcs = feats(Wc, sites); Fcs["y_phys"] = k * Fcs.y_phys
    for h in H:
        nwp = load_nwp(W, sites, k, h) if NWP else None
        X = build(F0, Fcs, y, W, gcs, h, nwp)
        ok = X.target.notna() & (X.zen_T < 85) & X.ycs_T.notna() & X.kc_last.notna()
        tr = ok & (X.index >= pd.Timestamp(d["train"][0], tz=X.index.tz)) & (X.index < pd.Timestamp(d["train"][1], tz=X.index.tz) + pd.Timedelta(days=1)) \
             & (X.index + pd.Timedelta(hours=h) < pd.Timestamp(d["train"][1], tz=X.index.tz) + pd.Timedelta(days=1))
        te = ok & (X.index >= pd.Timestamp(d["test"][0], tz=X.index.tz)) & (X.index < pd.Timestamp(d["test"][1], tz=X.index.tz) + pd.Timedelta(days=1))
        if tr.sum() < 300 or te.sum() < 300: continue
        fe = FEATS + (NFEATS if NWP else [])
        Xtr, ytr, Xte, yte = X.loc[tr, fe], X.target[tr], X.loc[te, fe], X.target[te].values
        P = {"Smart persistence": X.sp[te].values, "Day-ahead persistence": X.y_dm1_T[te].fillna(X.sp[te]).values}
        if NWP: P["NWP + physics"] = X.ynwp_T[te].fillna(X.ynwp_bm_T[te]).values
        g = lgbfit(Xtr, ytr); P["LightGBM (physics-informed)"] = g.predict(Xte)
        m = mlpfit(Xtr, ytr); P["MLP"] = m.predict(Xte.fillna(0))
        P["Ensemble"] = (P["LightGBM (physics-informed)"] + P["MLP"]) / 2
        # online update: retrain at the start of every test month on all data available up to then (expanding window)
        po = pd.Series(np.nan, index=Xte.index); months = Xte.index.to_period("M").unique()
        for mo in months:
            start = mo.start_time.tz_localize(X.index.tz) if mo.start_time.tzinfo is None else mo.start_time
            hist = ok & (X.index + pd.Timedelta(hours=h) < start) & (X.index >= pd.Timestamp(d["train"][0], tz=X.index.tz))
            gm = lgbfit(X.loc[hist, fe], X.target[hist]); sel = Xte.index.to_period("M") == mo
            po[sel] = gm.predict(Xte[sel])
        P["LightGBM, online-updated"] = po.values
        for name, p in P.items():
            e = np.clip(np.asarray(p, float), 0, 1.2) - yte
            rows.append(dict(site=key[0], system=key[1], h=h, model=name, nRMSE=float(np.sqrt(np.nanmean(e ** 2)) * 100), nMAE=float(np.nanmean(np.abs(e)) * 100), n=int(np.isfinite(e).sum())))
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
r = pd.DataFrame(rows); r.to_csv(OUTF, index=False)
s = r.groupby(["site", "h", "model"]).nRMSE.median().unstack("h"); pd.set_option("display.width", 200); print(s.round(2).to_string())
print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/forecast_v11.py
# ====================================================================================================
FILES['pvtwin/forecast_v11.py'] = r'''
"""Forecasting v11: as v2, and the hourly predictions of every model are saved for the Diebold-Mariano tests and the interval figure.
Forecasting v2: stronger learners and self-tuning for 1, 6 and 24 h ahead (all 67 systems; NWP=1 adds archived NWP for DKASC).
Learners per horizon: LightGBM, CatBoost, Extra Trees, MLP; stacked ensemble with non-negative weights from out-of-fold
predictions on the training year; self-tuning: forecast x trailing 7-day ratio of measured to forecast energy over targets
already observed at issue time. Also reports the daily-energy error of the 24-h forecasts."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "forecast_v1.py")).read().split("rows = []; t0 = time.time()")[0])
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor
from scipy.optimize import nnls
L = {"LightGBM": lambda: lgb.LGBMRegressor(**LGF),
     "CatBoost": lambda: CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, verbose=0, random_seed=42, thread_count=2),
     "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.7, n_jobs=2, random_state=42),
     "MLP": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42))}
def fp(name, Xtr, ytr, Xte):
    fill = name in ("MLP", "Extra Trees")
    m = L[name]().fit(Xtr.fillna(0) if fill else Xtr, ytr); return np.asarray(m.predict(Xte.fillna(0) if fill else Xte))
OUTF = f"{OUT}/forecast_v11{'_nwp' if NWP else ''}.csv"; rows = []; t0 = time.time(); SAVE = {}
for i, (key, d) in enumerate(SYS.items()):
    if ONLY and key[0] not in ONLY.split(","): continue
    W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
    if W.index.freq is None: W = W.asfreq("h"); y = y.reindex(W.index)
    F0 = feats(W, sites); Wc, gcs = clearsky_W(W, sites[0]); Fcs = feats(Wc, sites); Fcs["y_phys"] = k * Fcs.y_phys
    tz = F0.index.tz
    for h in H:
        X = build(F0, Fcs, y, W, gcs, h, load_nwp(W, sites, k, h) if NWP else None)
        ok = X.target.notna() & (X.zen_T < 85) & X.ycs_T.notna() & X.kc_last.notna()
        T1 = pd.Timestamp(d["train"][1], tz=tz) + pd.Timedelta(days=1)
        tr = ok & (X.index >= pd.Timestamp(d["train"][0], tz=tz)) & (X.index + pd.Timedelta(hours=h) < T1)
        te = ok & (X.index >= pd.Timestamp(d["test"][0], tz=tz)) & (X.index < pd.Timestamp(d["test"][1], tz=tz) + pd.Timedelta(days=1))
        tr, te, ok = tr.values, te.values, ok.values
        if tr.sum() < 300 or te.sum() < 300: continue
        fe = FEATS + (NFEATS if NWP else [])
        itr = np.where(tr)[0]; oof = {n: np.full(len(X), np.nan) for n in L}
        for f in np.array_split(itr, 3):
            trf = tr.copy(); trf[f] = False
            for n in L: oof[n][f] = fp(n, X.loc[trf, fe], X.target[trf], X.iloc[f][fe])
        A = np.column_stack([oof[n][itr] for n in L]); yv = X.target.values[itr]; g = np.isfinite(A).all(1) & np.isfinite(yv)
        w, _ = nnls(A[g], yv[g]); w = w / w.sum() if w.sum() > 0 else np.ones(len(L)) / len(L)
        sel = ok & (X.index >= pd.Timestamp(d["train"][0], tz=tz))           # predictions over train+test (train part needed for tuning history)
        P = {n: pd.Series(np.clip(fp(n, X.loc[tr, fe], X.target[tr], X.loc[sel, fe]), 0, 1.2), index=X.index[sel]) for n in L}
        P["Stacked ensemble"] = sum(wi * P[n] for wi, n in zip(w, L)); P["Persistence"] = pd.Series(np.where(h == 1, X.sp[sel], X.y_dm1_T[sel].fillna(X.sp[sel])), index=X.index[sel])
        if NWP: P["NWP + physics"] = X.ynwp_T[sel].fillna(X.ynwp_bm_T[sel])
        tgt = X.target[sel]
        te_m = X.index[sel].isin(X.index[te])
        SAVE[(key[0], key[1], h)] = pd.DataFrame({**{n: p.values for n, p in P.items()}, 'y': tgt.values, 'test': te_m}, index=X.index[sel]).astype({'test': bool})
        for n, p in P.items():
            for tune in (False, True):
                q = p.copy()
                if tune and n != "Persistence":
                    # target-time index: T = t + h; use only targets observed by issue time (T' <= t = T - h)
                    pt = pd.Series(q.values, index=q.index + pd.Timedelta(hours=h)); yt = pd.Series(tgt.values, index=pt.index)
                    full = pd.date_range(pt.index.min(), pt.index.max(), freq="h"); pt_f, yt_f = pt.reindex(full), yt.reindex(full)
                    use = (pt_f > 0.1) & yt_f.notna()
                    num = yt_f.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(h); den = pt_f.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(h)
                    c = (num / den).clip(0.7, 1.3).fillna(1.0).reindex(pt.index).values; q = pd.Series((q.values * c).clip(0, 1.2), index=q.index)
                elif tune: continue
                m = te[sel.values] if False else X.index[sel].isin(X.index[te])
                e = (q[m] - tgt[m]).dropna()
                row = dict(site=key[0], system=key[1], h=h, model=n, self_tuning=tune, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), nMAE=float(e.abs().mean() * 100))
                if h == 24:      # daily energy of the day-ahead forecast (days with >= 8 valid daylight targets)
                    tt = pd.Series(q[m].values, index=q[m].index + pd.Timedelta(hours=h)); yy = pd.Series(tgt[m].values, index=tt.index)
                    dd = pd.DataFrame({"p": tt, "y": yy}).dropna(); g2 = dd.groupby(dd.index.normalize()); cnt = g2.size()
                    D = g2.sum()[cnt >= 8]; row["daily_nRMSE"] = float(np.sqrt(((D.p - D.y) ** 2).mean()) / D.y.mean() * 100)
                rows.append(row)
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
r = pd.DataFrame(rows); r.to_csv(OUTF, index=False); pd.to_pickle(SAVE, OUTF.replace('.csv', '_pred.pkl')); pd.set_option("display.width", 220)
print(r.groupby(["site", "model", "self_tuning", "h"]).nRMSE.median().unstack("h").round(2).to_string()); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/intervals_aci_levels.py
# ====================================================================================================
FILES['pvtwin/intervals_aci_levels.py'] = r'''
"""Prediction intervals of the main model.
(a) Fixed-level adaptive intervals: quantiles of the relative residuals (y - p)/p of the past 14 days (daylight, p > 0.05),
    applied to the current self-tuned prediction p; nominal levels 50-90 %.
(b) Adaptive conformal inference (Gibbs & Candes 2021): the miscoverage level alpha_t is updated online after every
    daylight hour, alpha_{t+1} = alpha_t + gamma (alpha - err_t), so that the long-run coverage converges to the nominal level.
Coverage is evaluated on the daylight test hours with p > 0.02; per-system spread and a Wilcoxon test against the nominal level."""
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = pd.read_pickle("paper_out/generic/estimation_final_pred.pkl"); WIN = 14 * 24; GAMMA = 0.005
def run(D, level, aci):
    p = D.main.values.astype(float); y = D.y.values.astype(float); n = len(p); t = D.index
    ok = np.isfinite(p) & np.isfinite(y) & (p > 0.05); r = np.where(ok, (y - p) / np.where(ok, p, 1), np.nan)
    a0 = 1 - level; a = a0; lo = np.full(n, np.nan); hi = np.full(n, np.nan)
    tnum = np.asarray((t - t[0]) / pd.Timedelta(hours=1)).astype(np.int64)
    hist = []                                   # (hour, residual) of the past, appended causally
    from collections import deque
    q = deque()
    for i in range(n):
        while q and q[0][0] <= tnum[i] - WIN: q.popleft()
        if np.isfinite(p[i]) and p[i] > 0.02 and len(q) >= 30:
            v = np.fromiter((x[1] for x in q), float); aa = min(max(a, 0.0), 0.999)
            ql, qh = np.quantile(v, aa / 2), np.quantile(v, 1 - aa / 2); lo[i] = max(p[i] * (1 + ql), 0); hi[i] = p[i] * (1 + qh)
            if aci and np.isfinite(y[i]) and D.test.values[i]:
                e = float(not (lo[i] <= y[i] <= hi[i])); a = a + GAMMA * (a0 - e)
        if ok[i]: q.append((tnum[i], r[i]))
    return lo, hi
rows = []; KEEP = {}
for key, D in P.items():
    te = D.test.values.astype(bool) & np.isfinite(D.y.values) & (D.main.values > 0.02)
    for level in [0.5, 0.7, 0.9]:
        for aci in [False, True]:
            if not aci: continue
            lo, hi = run(D, level, aci); m = te & np.isfinite(lo)
            cov = float(((D.y.values >= lo) & (D.y.values <= hi))[m].mean()); wid = float(np.nanmean((hi - lo)[m]) * 100)
            rows.append(dict(site=key[0], system=key[1], level=level, method="ACI" if aci else "fixed", coverage=cov, width=wid))
            pass
    print(key, flush=True)
R = pd.DataFrame(rows); R.to_csv("paper_out/generic/intervals_aci_levels.csv", index=False); pd.set_option("display.width", 200)
for k, (lo, hi) in KEEP.items(): P[k]["lo_aci"] = lo; P[k]["hi_aci"] = hi
pass
print(R.groupby(["method", "level", "site"]).coverage.median().unstack().round(3))
for meth in []:
    S = R[(R.level == 0.8) & (R.method == meth)]
    for s, g in S.groupby("site"):
        pv = wilcoxon(g.coverage - 0.8).pvalue if len(g) > 5 else np.nan
        print(meth, s, "median %.3f IQR %.3f-%.3f min %.3f within2pt %d/%d below %d p=%.2g width %.1f" % (g.coverage.median(), g.coverage.quantile(.25), g.coverage.quantile(.75), g.coverage.min(), (abs(g.coverage - 0.8) <= 0.02).sum(), len(g), (g.coverage < 0.8).sum(), pv, g.width.median()))
'''

# ====================================================================================================
# pvtwin/intervals_v10.py
# ====================================================================================================
FILES['pvtwin/intervals_v10.py'] = r'''
"""prediction intervals, on the main model (stack + global 7-day self-tuning).
 * Twin intervals: relative-residual quantiles of the past 14 days, with and without adaptive conformal inference (ACI,
   eta = 0.005), nominal 50/70/80/90 %; sensitivity of ACI to eta.
 * Baselines: quantile LightGBM (alpha 0.1/0.9) trained on the training year minus its last 8 weeks;
   split conformalized quantile regression (CQR) calibrated on those 8 weeks; CQR with the ACI update on trailing 14-day
   conformity scores (adaptive CQR).
 * Scores: PICP (coverage), mean width, Winkler score, mean pinball loss; CRPS of the twin's predictive distribution
   (quantiles 5-95 % of recent relative residuals), approximated by the mean quantile score over 19 levels.
 * Conditional coverage of the 80 % interval by time of day and by clearness index; data for a reliability diagram."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
from collections import deque
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "estimation_models.py")).read(); exec(src.split("OUTF = ")[0])
P = pd.read_pickle(f"{OUT}/estimation_v10_pred.pkl"); WIN = 14 * 24
def run_rel(p, y, tnum, test, level, eta, levels=None):
    """causal intervals from relative residuals of the past 14 days; ACI if eta > 0. With `levels`, returns quantile paths."""
    n = len(p); ok = np.isfinite(p) & np.isfinite(y) & (p > 0.05); r = np.where(ok, (y - p) / np.where(ok, p, 1), np.nan)
    a0 = 1 - level; a = a0; lo = np.full(n, np.nan); hi = np.full(n, np.nan); q = deque()
    QP = None if levels is None else np.full((n, len(levels)), np.nan)
    for i in range(n):
        while q and q[0][0] <= tnum[i] - WIN: q.popleft()
        if np.isfinite(p[i]) and p[i] > 0.02 and len(q) >= 30:
            v = np.fromiter((x[1] for x in q), float); aa = min(max(a, 0.0), 0.999)
            lo[i] = max(p[i] * (1 + np.quantile(v, aa / 2)), 0); hi[i] = p[i] * (1 + np.quantile(v, 1 - aa / 2))
            if QP is not None: QP[i] = np.maximum(p[i] * (1 + np.quantile(v, levels)), 0)
            if eta > 0 and np.isfinite(y[i]) and test[i]:
                a = a + eta * (a0 - float(not (lo[i] <= y[i] <= hi[i])))
        if ok[i]: q.append((tnum[i], r[i]))
    return (lo, hi) if levels is None else QP
def run_cqr(ql, qh, y, tnum, test, calib, level=0.8, eta=0.0):
    """CQR: interval [ql - Q, qh + Q]; Q from calibration scores (split) or trailing 14-day scores with ACI (adaptive)."""
    n = len(ql); s = np.maximum(ql - y, y - qh); a0 = 1 - level; a = a0; lo = np.full(n, np.nan); hi = np.full(n, np.nan)
    sc = s[calib & np.isfinite(s)]
    Qs = np.quantile(sc, min(1, np.ceil((len(sc) + 1) * level) / len(sc))) if len(sc) > 30 else 0.0
    q = deque([(tnum[i], s[i]) for i in np.where(calib & np.isfinite(s))[0]])
    for i in range(n):
        if not test[i] or not np.isfinite(ql[i]): continue
        if eta == 0: Q = Qs
        else:
            while q and q[0][0] <= tnum[i] - WIN: q.popleft()
            v = np.fromiter((x[1] for x in q), float); Q = np.quantile(v, min(max(1 - a, 0.0), 1.0)) if len(v) > 30 else Qs
        lo[i] = max(ql[i] - Q, 0); hi[i] = qh[i] + Q
        if eta > 0 and np.isfinite(y[i]):
            a = a + eta * (a0 - float(not (lo[i] <= y[i] <= hi[i]))); q.append((tnum[i], s[i]))
    return lo, hi
def scores(lo, hi, y, m, a=0.2):
    lo, hi, y = lo[m], hi[m], y[m]; w = hi - lo
    ws = w + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi)
    pin = lambda q, t: np.maximum(t * (y - q), (t - 1) * (y - q))
    return dict(coverage=float(((y >= lo) & (y <= hi)).mean()), width=float(w.mean() * 100), winkler=float(ws.mean() * 100),
                pinball=float(((pin(lo, a / 2) + pin(hi, 1 - a / 2)) / 2).mean() * 100))
LEV = np.round(np.arange(0.05, 0.96, 0.05), 2)
rows, cond, rel = [], [], []; t0 = time.time()
if os.environ.get("RESUME") and os.path.exists(f"{OUT}/intervals_v10.csv"):
    rows = pd.read_csv(f"{OUT}/intervals_v10.csv").to_dict("records"); cond = pd.read_csv(f"{OUT}/intervals_v10_cond.csv").to_dict("records")
DONE = {(r["site"], r["system"]) for r in rows}
for i, (key, d) in enumerate(SYS.items()):
    if key not in P or key in DONE: continue
    D = P[key]; W, sites, y_ = d["W"], d["sites"], d["y"]
    F = addcal(feats(W, sites)); trm0 = mask(F, y_, d["train"])
    if F.index[trm0].dayofyear.nunique() < 330: F[["ds", "dc"]] = 0.0
    F = F.reindex(D.index); trm = pd.Series(trm0, index=feats(W, sites).index).reindex(D.index).fillna(False).values
    p = D.main.values.astype(float); y = D.y.values.astype(float); tnum = np.asarray((D.index - D.index[0]) / pd.Timedelta(hours=1)).astype(np.int64)
    test = D.test.values.astype(bool); te = test & np.isfinite(y) & (p > 0.02)
    tend = D.index[trm].max(); cal = trm & (D.index > tend - pd.Timedelta(days=56)); fit = trm & ~cal
    if fit.sum() < 300: cal = trm & (D.index > tend - pd.Timedelta(days=21)); fit = trm & ~cal
    out = {}
    for level in (0.5, 0.7, 0.8, 0.9):
        for eta in (0.0, 0.005):
            lo, hi = run_rel(p, y, tnum, test, level, eta); m = te & np.isfinite(lo)
            rows.append(dict(site=key[0], system=key[1], level=level, method="ACI" if eta else "recent errors", **scores(lo, hi, y, m, 1 - level)))
            rel.append(dict(site=key[0], system=key[1], level=level, method="ACI" if eta else "recent errors", coverage=rows[-1]["coverage"]))
            if level == 0.8: out["Twin, ACI" if eta else "Twin, recent errors"] = (lo, hi)
    for eta in (0.001, 0.002, 0.01, 0.02):
        lo, hi = run_rel(p, y, tnum, test, 0.8, eta); m = te & np.isfinite(lo)
        rows.append(dict(site=key[0], system=key[1], level=0.8, method=f"ACI eta={eta}", **scores(lo, hi, y, m)))
    # quantile LightGBM, split CQR, adaptive CQR
    Q = {}
    for qq in (0.1, 0.9):
        mdl = lgb.LGBMRegressor(objective="quantile", alpha=qq, n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
        mdl.fit(F[FULL][fit], y[fit]); Q[qq] = np.clip(mdl.predict(F[FULL]), 0, 1.2)
    ql, qh = np.minimum(Q[0.1], Q[0.9]), np.maximum(Q[0.1], Q[0.9])
    out["Quantile LightGBM"] = (np.where(test, ql, np.nan), np.where(test, qh, np.nan))
    out["CQR (split)"] = run_cqr(ql, qh, y, tnum, test, cal)
    out["CQR + ACI"] = run_cqr(ql, qh, y, tnum, test, cal, eta=0.005)
    for n_, (lo, hi) in out.items():
        m = te & np.isfinite(lo) & np.isfinite(hi)
        rows.append(dict(site=key[0], system=key[1], level=0.8, method=n_, **scores(np.asarray(lo, float), np.asarray(hi, float), y, m)))
    # CRPS of the twin's predictive distribution (recent relative residuals), mean quantile score over 19 levels
    QP = run_rel(p, y, tnum, test, 0.8, 0.0, levels=LEV); m = te & np.isfinite(QP).all(1)
    e = y[m][:, None] - QP[m]; qs = np.maximum(LEV * e, (LEV - 1) * e).mean(1) * 2
    rows.append(dict(site=key[0], system=key[1], level=np.nan, method="Twin CRPS", coverage=np.nan, width=np.nan, winkler=np.nan, pinball=float(qs.mean() * 100)))
    # conditional coverage of the 80 % ACI interval and of adaptive CQR
    kt = F.kt.values; hr = D.index.hour + D.index.minute / 60
    for meth in ("Twin, ACI", "CQR + ACI"):
        lo, hi = out[meth]; inside = (y >= lo) & (y <= hi); m = te & np.isfinite(lo)
        for lab, sel in [("kt<0.3", kt < 0.3), ("0.3-0.6", (kt >= 0.3) & (kt < 0.6)), ("kt>=0.6", kt >= 0.6),
                         ("before 10 h", hr < 10), ("10-14 h", (hr >= 10) & (hr < 14)), ("after 14 h", hr >= 14)]:
            mm = m & sel
            if mm.sum() >= 50: cond.append(dict(site=key[0], system=key[1], method=meth, bin=lab, coverage=float(inside[mm].mean()), n=int(mm.sum())))
    print(i, key, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/intervals_v10.csv", index=False); pd.DataFrame(cond).to_csv(f"{OUT}/intervals_v10_cond.csv", index=False)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/intervals_v10.csv", index=False); C = pd.DataFrame(cond); C.to_csv(f"{OUT}/intervals_v10_cond.csv", index=False)
pd.set_option("display.width", 220)
print(R.groupby(["method", "level", "site"])[["coverage", "width", "winkler", "pinball"]].median().round(3).to_string())
print(C.groupby(["method", "bin", "site"]).coverage.median().unstack().round(3).to_string()); print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/metadata_v10.py
# ====================================================================================================
FILES['pvtwin/metadata_v10.py'] = r'''
"""cold-start sensitivity, all 67 systems, no training data used:
the physics core with the first-week scale lambda, static and self-tuned (global 7-day factor started at the beginning
of the evaluation period), evaluated over the test period.
 (a) metadata errors: tilt +/-10 deg, azimuth +/-10 deg (fixed systems), nameplate +/-10 %;
 (b) start month: the first week used for lambda starts in each of the 12 months before the test period ends
     (any week of the training or test year), instead of the first week of the training year;
 (c) timestamp convention: hourly stamps shifted by -30 / +30 min (sun position at the interval start / end)."""
import os, sys, time, dataclasses, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "noise_fair.py")).read().split("rows = []")[0])
def tune(p, yv):
    use = (p > 0.1) & yv.notna()
    num = yv.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def lam_at(F, y, start):
    m = (F.index >= start) & (F.index < start + pd.Timedelta(days=7)) & (F.kt > 0.5).values & (F.zenith < 70).values & (F.y_phys > 0.1).values & y.notna().values
    return float(np.median(y[m] / F.y_phys[m])) if m.sum() >= 5 else np.nan
def score(p, y, te):
    e = (p[te] - y[te]).dropna(); D = pd.DataFrame({"p": p[te], "y": y[te]}).dropna(); g = D.groupby(D.index.to_period("M")); n = g.size(); M = g.sum()[n >= 150]
    return float(np.sqrt((e ** 2).mean()) * 100), float((M.p - M.y).abs().mean() / M.y.mean() * 100) if len(M) else np.nan
rows = []; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    W, sites, y = d["W"], d["sites"], d["y"]
    F0 = feats(W, sites); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    start0 = F0.index[tr][0]
    def run(F, lab, lam=None, start=start0):
        lam = lam_at(F, y, start) if lam is None else lam
        if not np.isfinite(lam): return
        ok = mask(F, y, (str(F.index[tr][0].date()), d["test"][1])); p = (lam * F.y_phys).clip(0, 1.2).where(ok)
        pt = tune(p.where(pd.Series(te, index=F.index)), y)                                           # tuning starts at the evaluation period
        for tuned, pp in ((False, p), (True, pt)):
            r, m = score(pp, y, pd.Series(te, index=F.index) & pp.notna())
            rows.append(dict(site=key[0], system=key[1], case=lab, self_tuning=tuned, nRMSE=r, monthly_nMAE=m, lam=lam))
    run(F0, "reference")
    fixed = all(s.tracking == "fixed" for s in sites)
    if fixed:
        for dt in (-10, 10): run(feats(W, [dataclasses.replace(s, tilt=(s.tilt if s.tilt is not None else abs(s.lat)) + dt) for s in sites]), f"tilt {dt:+d} deg")
        for da in (-10, 10): run(feats(W, [dataclasses.replace(s, azimuth=((s.azimuth if s.azimuth is not None else (0 if s.lat < 0 else 180)) + da) % 360) for s in sites]), f"azimuth {da:+d} deg")
    for f_ in (0.9, 1.1):
        lam0 = lam_at(F0, y, start0); run(F0, f"nameplate {int(round((f_ - 1) * 100)):+d} %", lam=lam0 * f_)      # wrong nameplate, scale from first week absorbs it
    # (b) start month
    for k_ in range(12):
        st = pd.Timestamp(d["test"][1], tz=F0.index.tz) - pd.DateOffset(months=12 - k_)
        if st < F0.index[0]: continue
        run(F0, f"start month {k_ + 1:02d}", start=st)
    # (c) timestamp convention
    for sh in (-30, 30):
        Ws = W.copy(); Ws.index = Ws.index + pd.Timedelta(minutes=sh); Fs = feats(Ws, sites); Fs.index = Fs.index - pd.Timedelta(minutes=sh)
        run(Fs, f"timestamp {sh:+d} min")
    print(i, key, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/metadata_v10.csv", index=False)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/metadata_v10.csv", index=False); pd.set_option("display.width", 220)
R["case2"] = R.case.where(~R.case.str.startswith("start month"), "start month (12)")
print(R.groupby(["case2", "self_tuning", "site"])[["nRMSE", "monthly_nMAE"]].median().unstack("site").round(2).to_string())
S = R[R.case.str.startswith("start month")].groupby(["site", "system", "self_tuning"])[["nRMSE", "monthly_nMAE"]].agg(["min", "max", "median"])
print(S.groupby(["site", "self_tuning"]).median().round(2).to_string()); print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/nasa_prep.py
# ====================================================================================================
FILES['pvtwin/nasa_prep.py'] = r'''
"""NASA POWER hourly CSVs -> pvtwin weather frames; time-stamp convention checked against on-site GHI by lag correlation;
GHI accuracy of NASA POWER and Open-Meteo against the DKASC pyranometer (hourly, daylight)."""
import os, sys, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(HERE))
OUT = "paper_out/generic"
def read_power(path, tz, shift_min):
    d = pd.read_csv(path, skiprows=lambda i: i < 30 and not open(path).readlines()[i].startswith("YEAR") and i < [j for j, l in enumerate(open(path)) if l.startswith("YEAR")][0])
    t = pd.to_datetime(dict(year=d.YEAR, month=d.MO, day=d.DY, hour=d.HR)).dt.tz_localize("UTC") + pd.Timedelta(minutes=shift_min)
    w = pd.DataFrame({"ghi": d.ALLSKY_SFC_SW_DWN.values, "temp": d.T2M.values, "wind": d.WS2M.values}, index=t).replace(-999, np.nan)
    return w.tz_convert(tz)
src = open("dkasc_pv_pipeline.py").read()
exec(compile(src.split("# ## 5. Task A")[0], "pipeline_head", "exec"))
TZD = "Australia/Darwin"; idx = df.index.tz_localize(TZD)
g = pd.Series(df[W + "Global_Horizontal_Radiation"].values, index=idx).tz_convert("UTC")
gh = g.resample("1h").mean().where(g.resample("1h").count() >= 10); gh.index = gh.index + pd.Timedelta(minutes=30)   # mid-hour stamps
res = {}
lag = {}
for sh in (-90, -30, 30, 90):
    w = read_power(sys.argv[1], "UTC", sh); j = pd.concat([gh.rename("s"), w.ghi.rename("n")], axis=1).dropna()
    lag[sh] = float(j.corr().iloc[0, 1])
best = max(lag, key=lag.get); res["nasa_shift_min"] = best; res["lag_corr"] = lag
print("lag correlations:", {k: round(v, 4) for k, v in lag.items()}, "-> shift", best)
wa = read_power(sys.argv[1], TZD, best); wa.to_pickle(f"{OUT}/nasa_dkasc.pkl")
wh = read_power(sys.argv[2], "Asia/Hong_Kong", best); wh.to_pickle(f"{OUT}/nasa_hkust.pkl")
om = pd.read_pickle(f"{OUT}/openmeteo_dkasc.pkl").tz_convert("UTC")
j = pd.concat([gh.rename("s"), wa.ghi.tz_convert("UTC").rename("nasa"), om.ghi.rename("om")], axis=1).dropna(); j = j[j.s > 20]
for c in ("nasa", "om"):
    e = j[c] - j.s; dj = j.resample("D").sum(); dj = dj[dj.s > 500]; de = dj[c] - dj.s
    res[c] = dict(hourly_nRMSE=float(np.sqrt((e ** 2).mean()) / j.s.mean() * 100), hourly_MBE=float(e.mean() / j.s.mean() * 100),
                  daily_nRMSE=float(np.sqrt((de ** 2).mean()) / dj.s.mean() * 100), r=float(np.corrcoef(j[c], j.s)[0, 1]))
print(json.dumps(res, indent=1)); json.dump(res, open(f"{OUT}/nasa_check_dkasc.json", "w"), indent=1)
'''

# ====================================================================================================
# pvtwin/noise_fair.py
# ====================================================================================================
FILES['pvtwin/noise_fair.py'] = r'''
"""Fair noise-robustness test on all 67 systems (hourly): Gaussian noise added to GHI and air temperature at
SNR = 20, 10, 5, 2 dB (per-signal power over daylight), propagated through the physics core. Every model is trained
(a) on clean data and (b) with noise injection (each training row duplicated with noise at a random SNR in 2-20 dB)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(HERE))
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from pvtwin import physics_features, GEN_FEATS
t0 = time.time(); OUT = "paper_out/generic"
SYS = pd.read_pickle(f"{OUT}/sys_w_onsite.pkl")
ONLY = os.environ.get("SITES"); SNRS = [20, 10, 5, 2]; SEEDS = [0, 1]
BB = ["ghi_k", "temp", "kt", "cos_zenith", "hs", "hc"]
def combine(fr):
    if len(fr) == 1: return fr[0]
    out = fr[0].copy()
    for c in ["y_phys", "poa_k", "tcell", "cos_aoi"]: out[c] = sum(f[c] for f in fr) / len(fr)
    return out
def feats(Wx, sites):
    F = combine([physics_features(Wx, s) for s in sites]); h = F.index.hour + F.index.minute / 60
    F["hs"], F["hc"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24); return F
def add_noise(W, day, snr, rng):
    out = W.copy()
    for c in ["ghi", "temp"]:
        x = W[c].values.astype(float); p = np.nanmean(x[day] ** 2)
        sd = np.sqrt(p / 10 ** (np.asarray(snr) / 10)); out[c] = x + rng.normal(0, 1, len(x)) * sd
    out["ghi"] = out["ghi"].clip(lower=0); return out
def mask(F, y, per):
    a, b = per; t = (F.index >= pd.Timestamp(a, tz=F.index.tz)) & (F.index < pd.Timestamp(b, tz=F.index.tz) + pd.Timedelta(days=1))
    return t & (F["zenith"] < 85).values & F[["y_phys", "ghi_k", "temp"]].notna().all(axis=1).values & y.notna().values
def fit_all(F, y, k):
    LG = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)
    M = {"Physics + scale": lambda G: k * G.y_phys}
    m = lgb.LGBMRegressor(**LG).fit(F[GEN_FEATS], y - F.y_phys); M["Hybrid (proposed)"] = lambda G, m=m: G.y_phys + m.predict(G[GEN_FEATS])
    m = lgb.LGBMRegressor(**LG).fit(F[BB], y); M["LightGBM"] = lambda G, m=m: m.predict(G[BB])
    m = xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, n_jobs=2, random_state=42).fit(F[BB], y); M["XGBoost"] = lambda G, m=m: m.predict(G[BB])
    m = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=2, random_state=42).fit(F[BB], y); M["Random forest"] = lambda G, m=m: m.predict(G[BB])
    m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)).fit(F[BB].fillna(0), y); M["MLP"] = lambda G, m=m: m.predict(G[BB].fillna(0))
    X = lambda G: np.c_[G.poa_k, G.poa_k ** 2, G.poa_k * G.temp]
    m = LinearRegression(fit_intercept=False).fit(X(F), y); M["PVUSA regression"] = lambda G, m=m: m.predict(X(G))
    return M
rows = []
for i, (key, d) in enumerate(SYS.items()):
    if ONLY and key[0] not in ONLY.split(","): continue
    W, sites, y = d["W"], d["sites"], d["y"]
    F0 = feats(W, sites); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"]); day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
    if tr.sum() < 300 or te.sum() < 300: continue
    k = d.get("k", 1.0)
    rng = np.random.default_rng(1000 + i)
    Wn = add_noise(W, day, rng.uniform(2, 20, len(W)), rng); Fn = feats(Wn, sites)
    Ftr, ytr = F0[tr], y[tr]
    Faug = pd.concat([Ftr, Fn[tr]]); yaug = pd.concat([ytr, ytr]); ok = Faug[["y_phys", "ghi_k", "temp"]].notna().all(axis=1)
    models = {"clean": fit_all(Ftr, ytr, k), "noise injection": fit_all(Faug[ok], yaug[ok], k)}
    tests = [("clean", 0, F0)]
    for snr in SNRS:
        for sd in SEEDS:
            tests.append((snr, sd, feats(add_noise(W, day, snr, np.random.default_rng(10 * snr + sd + 77 * i)), sites)))
    yte = y[te].values
    for regime, M in models.items():
        for snr, sd, Ft in tests:
            G = Ft[te]
            for name, f in M.items():
                if regime == "noise injection" and name == "Physics + scale": continue
                e = np.clip(np.asarray(f(G)), 0, 1.2) - yte
                rows.append(dict(site=key[0], system=key[1], model=name, training=regime, snr=snr, seed=sd, nRMSE=float(np.sqrt(np.nanmean(e ** 2)) * 100)))
    if i % 5 == 0:
        print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(f"{OUT}/noise_fair.csv", index=False)
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/noise_fair.csv", index=False)
s = r.groupby(["site", "system", "model", "training", "snr"]).nRMSE.mean().reset_index()
t = s.groupby(["model", "training", "snr"]).nRMSE.median().unstack()[["clean"] + SNRS]
pd.set_option("display.width", 220); print(t.round(2).to_string())
print(s.groupby(["site", "model", "training", "snr"]).nRMSE.median().unstack()[["clean", 5, 2]].round(2).to_string())
print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/openmeteo_prep.py
# ====================================================================================================
FILES['pvtwin/openmeteo_prep.py'] = r'''
"""Convert the Open-Meteo archive CSVs to the pvtwin weather format and compare them with the on-site sensors.
usage: python3 openmeteo_prep.py <dkasc csv> <hkust csv>"""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SOLAR = os.path.dirname(HERE)
sys.path.insert(0, HERE); os.chdir(SOLAR)
from pvtwin import OpenMeteoAdapter
OUT = "paper_out/generic"; os.makedirs(OUT, exist_ok=True)

def read(path):
    d = pd.read_csv(path, skiprows=3)
    js = {"hourly": {"time": d["time"].tolist(), "shortwave_radiation": d.iloc[:, 1].tolist(), "diffuse_radiation": d.iloc[:, 2].tolist(),
                     "temperature_2m": d.iloc[:, 4].tolist(), "relative_humidity_2m": d.iloc[:, 5].tolist(),
                     "wind_speed_10m": d.iloc[:, 6].tolist(), "cloud_cover": d.iloc[:, 7].tolist()}}
    return js

class S: pass
res = {}
for name, path, tz in [("dkasc", sys.argv[1], "Australia/Darwin"), ("hkust", sys.argv[2], "Asia/Hong_Kong")]:
    s = S(); s.tz = tz
    om = OpenMeteoAdapter.parse(OpenMeteoAdapter.__new__(OpenMeteoAdapter), read(path)) if False else None
    a = OpenMeteoAdapter.__new__(OpenMeteoAdapter); a.site = s
    om = a.parse(read(path))
    om.to_pickle(f"{OUT}/openmeteo_{name}.pkl")
    res[name] = dict(start=str(om.index.min()), end=str(om.index.max()), hours=len(om), missing=float(om.ghi.isna().mean()))
    print(name, res[name])

# sensor-versus-online comparison (hourly, daylight)
src = open("dkasc_pv_pipeline.py").read()
exec(compile(src.split("# ## 5. Task A")[0], "pipeline_head", "exec"))
idx = df.index.tz_localize("Australia/Darwin")
g = pd.Series(df[W + "Global_Horizontal_Radiation"].values, index=idx); t = pd.Series(df[W + "Weather_Temperature_Celsius"].values, index=idx)
gu, tu = g.tz_convert("UTC"), t.tz_convert("UTC")
gh = gu.resample("1h").mean().where(gu.resample("1h").count() >= 10); gh.index = (gh.index + pd.Timedelta(minutes=30)).tz_convert("Australia/Darwin")
th = tu.resample("1h").mean(); th.index = (th.index + pd.Timedelta(minutes=30)).tz_convert("Australia/Darwin")
om = pd.read_pickle(f"{OUT}/openmeteo_dkasc.pkl").tz_convert("Australia/Darwin")
whk = pd.read_pickle("hkust_work/out/weather_hourly.pkl"); whk.index = whk.index.tz_localize("Asia/Hong_Kong") + pd.Timedelta(minutes=30)
omh = pd.read_pickle(f"{OUT}/openmeteo_hkust.pkl").tz_convert("Asia/Hong_Kong")
cmp_rows = []
for site, gs, ts, o in [("DKASC", gh, th, om), ("HKUST", whk.ghi, whk.temp, omh)]:
    j = pd.concat([gs.rename("s"), o.ghi.rename("o"), ts.rename("ts"), o.temp.rename("to")], axis=1).dropna()
    j = j[j.o > 50]
    ms = j.s.resample("MS").sum(); mo = j.o.resample("MS").sum(); m = (ms / mo).dropna()
    for ts_, v in m.items(): cmp_rows.append(dict(site=site, year=ts_.year, month=ts_.month, sensor_over_online=float(v)))
    r = float(np.corrcoef(j.s, j.o)[0, 1]); rm = float(np.sqrt(((j.s - j.o) ** 2).mean())); bias = float((j.s - j.o).mean())
    res[site] = dict(ghi_corr=r, ghi_rmse=rm, ghi_bias=bias, temp_rmse=float(np.sqrt(((j.ts - j.to) ** 2).mean())))
    print(site, {k: round(v, 3) for k, v in res[site].items()})
cm = pd.DataFrame(cmp_rows); cm.to_csv(f"{OUT}/sensor_vs_online_monthly.csv", index=False)
print(cm.pivot_table(index=["site", "year"], columns="month", values="sensor_over_online").round(2).to_string())
json.dump(res, open(f"{OUT}/openmeteo_check.json", "w"), indent=1, default=str)
'''

# ====================================================================================================
# pvtwin/pakistan_all.py
# ====================================================================================================
FILES['pvtwin/pakistan_all.py'] = r'''
"""Runs pakistan_check.py for the nine ESMAP stations (file names as in econ_pakistan.py)."""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); os.chdir(ROOT)
src = open(os.path.join(HERE, "econ_pakistan.py")).read(); C = {}
exec(src[src.index("C = {"):src.index("def ground")])
for name, (qc, lat, lon, om, na) in C.items():
    r = subprocess.run([sys.executable, "pvtwin/pakistan_check.py", name, f"data/raw/{qc}", str(lat), str(lon), f"data/raw/{om}", f"data/raw/{na}"])
    if r.returncode: sys.exit(f"pakistan_check failed for {name}")
print("nine stations done")
'''

# ====================================================================================================
# pvtwin/pakistan_check.py
# ====================================================================================================
FILES['pvtwin/pakistan_check.py'] = r'''
"""How good is online weather in Pakistan? World Bank ESMAP ground stations (Tier-1/2 pyranometers, 10-min, QC data)
against Open-Meteo and NASA POWER, and the resulting error of a sensor-free PV estimate (1 kWp, south, tilt = latitude).
usage: python pakistan_check.py <name> <esmap_qc.csv> <lat> <lon> <open-meteo.csv> <nasa.csv>"""
import os, sys, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(HERE))
from pvtwin import Site, physics_features
name, qc, lat, lon, omf, naf = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
OUT = "paper_out/pakistan"; os.makedirs(OUT, exist_ok=True)
g = pd.read_csv(qc, usecols=["time", "ghi_pyr", "air_temperature"]); g["time"] = pd.to_datetime(g.time)
g = g.set_index("time"); g.index = g.index.tz_localize("UTC") - pd.Timedelta(hours=5)          # UTC+5 -> UTC
g.loc[~g.ghi_pyr.between(-10, 1500), "ghi_pyr"] = np.nan; g["ghi_pyr"] = g.ghi_pyr.clip(lower=0)
def hourly(shift):
    s = g.copy(); s.index = s.index + pd.Timedelta(minutes=shift)
    h = s.resample("1h").mean().where(s.ghi_pyr.resample("1h").count() >= 5); h.index = h.index + pd.Timedelta(minutes=30); return h
d = pd.read_csv(omf, skiprows=3); d.columns = [c.split(" (")[0] for c in d.columns]; om = pd.DataFrame({"ghi": d.shortwave_radiation.values, "temp": d.temperature_2m.values, "wind": d.wind_speed_10m.values / 3.6},
                                                     index=pd.to_datetime(d.time).dt.tz_localize("UTC") - pd.Timedelta(minutes=30))
lines = open(naf).readlines(); k = [i for i, l in enumerate(lines) if l.startswith("YEAR")][0]
n = pd.read_csv(naf, skiprows=k); na = pd.DataFrame({"ghi": n.ALLSKY_SFC_SW_DWN.values, "temp": n.T2M.values, "wind": (n.WS2M if "WS2M" in n else n.WS10M * 0.75).values},
                                                    index=pd.to_datetime(dict(year=n.YEAR, month=n.MO, day=n.DY, hour=n.HR)).dt.tz_localize("UTC") + pd.Timedelta(minutes=30)).replace(-999, np.nan)
# logger convention: 10-min stamps at interval end (shift -5 min) or start (+5 min); choose by agreement with both online sources
lagc = {sh: float(pd.concat([hourly(sh).ghi_pyr, om.ghi, na.ghi], axis=1).dropna().corr().iloc[0, 1:].mean()) for sh in (-5, 5)}
sh = max(lagc, key=lagc.get); gh = hourly(sh)
res = dict(site=name, period=[str(g.index.min()), str(g.index.max())], logger_shift_min=sh, lag_corr=lagc, ground_hours=int(gh.ghi_pyr.notna().sum()))
seas = {12: "Winter (Dec-Feb)", 1: "Winter (Dec-Feb)", 2: "Winter (Dec-Feb)", 3: "Spring (Mar-May)", 4: "Spring (Mar-May)", 5: "Spring (Mar-May)",
        6: "Monsoon (Jun-Sep)", 7: "Monsoon (Jun-Sep)", 8: "Monsoon (Jun-Sep)", 9: "Monsoon (Jun-Sep)", 10: "Autumn (Oct-Nov)", 11: "Autumn (Oct-Nov)"}
site = Site(name, lat, lon, "Asia/Karachi", 1.0, "mono-Si", tilt=round(lat), azimuth=180)
Fg = physics_features(pd.DataFrame({"ghi": gh.ghi_pyr, "temp": gh.air_temperature}).dropna().tz_convert("Asia/Karachi"), site)
rows = []
for src, w in [("Open-Meteo", om), ("NASA POWER", na)]:
    j = pd.concat([gh.ghi_pyr.rename("s"), w.ghi.rename("o")], axis=1).dropna(); j = j[j.s > 20]
    e = j.o - j.s; dj = j.resample("D").sum(); dj = dj[(j.s.resample("D").count() >= 8) & (dj.s > 500)]; de = dj.o - dj.s
    r = dict(source=src, hourly_nRMSE=float(np.sqrt((e ** 2).mean()) / j.s.mean() * 100), hourly_MBE=float(e.mean() / j.s.mean() * 100),
             r=float(np.corrcoef(j.o, j.s)[0, 1]), daily_nRMSE=float(np.sqrt((de ** 2).mean()) / dj.s.mean() * 100), daily_MBE=float(de.mean() / dj.s.mean() * 100))
    for m, gg in dj.groupby(dj.index.month.map(seas)):
        r[f"MBE {m}"] = float((gg.o - gg.s).sum() / gg.s.sum() * 100)
    # PV energy: physics core with online weather vs with the ground pyranometer (+ ground temperature)
    Fo = physics_features(w[["ghi", "temp", "wind"]].dropna().tz_convert("Asia/Karachi"), site)
    pj = pd.concat([Fg.y_phys.rename("g"), Fo.y_phys.rename("o")], axis=1).dropna()
    pd_ = pj.resample("D").sum(); pd_ = pd_[pj.g.resample("D").count() >= 8]; pd_ = pd_[pd_.g > 0.5]
    first = pd_.index[:7]; kk = float(pd_.g[first].sum() / pd_.o[first].sum())                 # one-week scale from 'inverter' energy
    for lab, s_ in [("raw", 1.0), ("1-wk scale", kk)]:
        de = s_ * pd_.o - pd_.g
        r[f"PV daily nRMSE ({lab})"] = float(np.sqrt((de ** 2).mean()) / pd_.g.mean() * 100)
        mo = (s_ * pd_.o).resample("MS").sum() / pd_.g.resample("MS").sum() - 1
        r[f"PV monthly |err| median ({lab})"] = float(mo.abs().median() * 100)
    r["PV annual energy bias (raw)"] = float(pd_.o.sum() / pd_.g.sum() * 100 - 100)
    rows.append(r)
t = pd.DataFrame(rows).set_index("source"); t.to_csv(f"{OUT}/{name}_online_vs_ground.csv")
res["table"] = t.round(2).to_dict(); json.dump(res, open(f"{OUT}/{name}_check.json", "w"), indent=1, default=str)
print({k: v for k, v in res.items() if k != "table"}); pd.set_option("display.width", 200); print(t.T.round(2).to_string())
'''

# ====================================================================================================
# pvtwin/pakistan_synth2.py
# ====================================================================================================
FILES['pvtwin/pakistan_synth2.py'] = r'''
"""Semi-synthetic Pakistan test with a REALISTIC reference system (not the twin's own physics core).
The 'measured' power of a 1 kWp array (south, tilt = latitude) is simulated from the GROUND irradiance and temperature with
model choices and losses that differ from the twin's physics core:
  Perez transposition (twin: Hay-Davies); Faiman cell temperature (twin: Sandia); temperature coefficient -0.40 %/K;
  system losses 10 % (twin assumes 14 %); soiling that accumulates at 0.15 %/day (0.3 %/day Nov-Feb, smog/dust season)
  with cleaning every 30 days; inverter clipping at a DC/AC ratio of 1.25; 1 % white measurement noise.
The twin sees only NASA POWER weather and this power. Variants: physics core only; + first-week scale; + hourly self-tuning."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(HERE))
exec(open(os.path.join(HERE, "econ_pakistan.py")).read().split("Y = {}")[0])
import pvlib
def truth(G, lat, lon, tilt, rng):
    loc = pvlib.location.Location(lat, lon, tz="Asia/Karachi"); sp = loc.get_solarposition(G.index)
    er = pvlib.irradiance.erbs(G.ghi, sp.zenith, G.index); dni_x = pvlib.irradiance.get_extra_radiation(G.index)
    am = pvlib.atmosphere.get_relative_airmass(sp.apparent_zenith)
    poa = pvlib.irradiance.get_total_irradiance(tilt, 180, sp.apparent_zenith, sp.azimuth, er["dni"], G.ghi, er["dhi"], dni_extra=dni_x, airmass=am, model="perez")["poa_global"].fillna(0)
    tc = pvlib.temperature.faiman(poa, G.temp, wind_speed=1.0)
    dc = poa / 1000 * (1 - 0.0040 * (tc - 25))
    day = np.arange(len(G)) / 24.0; rate = np.where(G.index.month.isin([11, 12, 1, 2]), 0.003, 0.0015)
    soil = np.zeros(len(G)); acc = 0.0
    for j in range(len(G)):
        if j % (24 * 30) == 0: acc = 0.0
        acc += rate[j] / 24; soil[j] = acc
    ac = np.minimum(dc * (1 - 0.10) * (1 - soil), 0.8)
    return pd.Series(np.clip(ac * (1 + 0.01 * rng.normal(size=len(G))), 0, None), index=G.index).where(sp.zenith < 90, 0.0)
syn = []
for name, (qc, lat, lon, omf, naf) in C.items():
    gw = ground(qc); om, na = online(omf, naf)
    site = Site(name, lat, lon, "Asia/Karachi", 1.0, "mono-Si", tilt=round(lat), azimuth=180)
    G = gw.dropna().tz_convert("Asia/Karachi"); y = truth(G, lat, lon, round(lat), np.random.default_rng(11))
    N = na.reindex(gw.index).dropna().tz_convert("Asia/Karachi"); yp = physics_features(N, site).y_phys
    J = pd.DataFrame({"y": y, "p": yp}).dropna(); J = J[(J.y > 0.01) | (J.p > 0.01)]
    start = J.index.min(); wk = J[J.index < start + pd.Timedelta(days=7)]; wk = wk[wk.p > 0.3]
    k = float((wk.y / wk.p).median()) if len(wk) > 5 else 1.0
    full = J.reindex(pd.date_range(J.index.min(), J.index.max(), freq="h")); use = (full.p * k > 0.1) & full.y.notna()
    num = full.y.where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(1); den = (full.p * k).where(use, 0).rolling(24 * 7, min_periods=12).sum().shift(1)
    tuned = (full.p * k * (num / den).clip(0.7, 1.3).fillna(1.0)).reindex(J.index)
    ev = J.index >= start + pd.Timedelta(days=7)
    for n, p in [("NASA POWER + physics core", J.p), ("+ first-week scale", J.p * k), ("+ hourly self-tuning", tuned)]:
        e = (p[ev] - J.y[ev]).dropna(); D = pd.DataFrame({"p": p[ev], "y": J.y[ev]}).dropna(); dg = D.groupby(D.index.normalize()); Dd = dg.sum()[dg.size() >= 8]
        Mg = D.groupby(D.index.to_period("M")); Mm = Mg.sum()[Mg.size() >= 150]
        syn.append(dict(station=name, variant=n, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), nMAE=float(e.abs().mean() * 100),
                        daily_nRMSE=float(np.sqrt(((Dd.p - Dd.y) ** 2).mean()) / Dd.y.mean() * 100), monthly_nMAE=float((Mm.p - Mm.y).abs().mean() / Mm.y.mean() * 100),
                        energy_bias=float((D.p.sum() / D.y.sum() - 1) * 100)))
    print(name, flush=True)
S = pd.DataFrame(syn); S.to_csv("paper_out/pakistan/semisynthetic_realistic.csv", index=False); pd.set_option("display.width", 200)
print(S.round(2).to_string()); print(S.groupby("variant")[["nRMSE", "nMAE", "daily_nRMSE", "monthly_nMAE", "energy_bias"]].median().round(2))
'''

# ====================================================================================================
# pvtwin/plr_synthetic_v10.py
# ====================================================================================================
FILES['pvtwin/plr_synthetic_v10.py'] = r'''
"""validation of the degradation layer on injected losses.
Semi-synthetic: for each fixed DKASC array, the real daily performance index (2015-2025, with its real gaps, noise and
seasonality) is detrended by its own year-on-year (YoY) PLR, a known PLR r is injected (r = 0, -0.25, -0.5, -1.0 %/yr),
and the detrended residuals are block-resampled (blocks of 30 days, keeping the calendar and the gaps) to make 100
replicates. Each replicate is analysed exactly as in the paper: YoY ratios, median, block bootstrap of the YoY ratios
(blocks of 20, 500 samples) for the 95 % interval. Reported: bias of the median PLR and coverage of the interval."""
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PI = pd.read_pickle("paper_out/multiyear/pi_daily.pkl")
def yoy(s):
    s = s.dropna(); s.index = s.index.normalize(); prev = s.reindex(s.index - pd.Timedelta(days=365)); prev.index = s.index
    r = (s / prev).dropna(); return r[(r > 0.5) & (r < 1.5)]
def plr_ci_year(r, rng, B=500):
    """cluster bootstrap over year pairs: resample the years of the YoY ratios with replacement"""
    g = {k: v.values for k, v in r.groupby(r.index.year)}; ks = list(g); est = (np.median(r.values) - 1) * 100
    bs = np.array([np.median(np.concatenate([g[k] for k in rng.choice(ks, len(ks))])) for _ in range(B)])
    return est, (np.quantile(bs, 0.025) - 1) * 100, (np.quantile(bs, 0.975) - 1) * 100
def plr_ci(r, rng, B=500, L=20):
    v = r.values; n = len(v); nb = int(np.ceil(n / L)); est = (np.median(v) - 1) * 100
    bs = np.array([np.median(v[((rng.integers(0, n, nb)[:, None] + np.arange(L)) % n).ravel()[:n]]) for _ in range(B)])
    return est, (np.quantile(bs, 0.025) - 1) * 100, (np.quantile(bs, 0.975) - 1) * 100
rows = []; rng = np.random.default_rng(11)
for a in ["A2", "A3", "A4", "A5"]:
    s = PI[(a, "Hybrid (trained first year)")].dropna(); s = s[s.between(0.3, 1.7)]
    t = (s.index - s.index[0]).days.values / 365.25
    r0 = (np.median(yoy(s).values) - 1)                                  # own PLR (fraction per year)
    resid = s / (1 + r0 * t)                                             # detrended index
    days = s.index; yr = days.year.values; doy = np.minimum(days.dayofyear.values, 365)
    years = np.unique(yr); R_by = {y_: (lambda q: q[~q.index.duplicated()])(pd.Series(resid.values[yr == y_], index=doy[yr == y_])) for y_ in years}
    for r_inj in (0.0, -0.0025, -0.005, -0.01):
        for rep in range(100):
            # whole-year resampling of the detrended residuals, matched by day of year (keeps season and the real gaps)
            vals = np.full(len(s), np.nan); perm = rng.permutation(years)
            for y_, ys_ in zip(years, perm):
                src = R_by[ys_]; m = yr == y_
                vals[m] = src.reindex(doy[m]).values
            vals = pd.Series(vals).interpolate(limit_direction="both").values
            x = pd.Series(vals * (1 + r_inj * t), index=days)
            yy = yoy(x); est, lo, hi = plr_ci(yy, rng); _, lo2, hi2 = plr_ci_year(yy, rng)
            rows.append(dict(array=a, injected=r_inj * 100, rep=rep, est=est, lo=lo, hi=hi, covered=float(lo <= r_inj * 100 <= hi),
                             lo_year=lo2, hi_year=hi2, covered_year=float(lo2 <= r_inj * 100 <= hi2)))
        print(a, r_inj, flush=True)
R = pd.DataFrame(rows); R.to_csv("paper_out/multiyear/plr_synthetic_v10.csv", index=False)
S = R.assign(bias=R.est - R.injected, width=R.hi - R.lo).groupby(["injected", "array"]).agg(bias=("bias", "median"), mad=("bias", lambda v: np.median(np.abs(v))), coverage=("covered", "mean"), width=("width", "median"), coverage_year=("covered_year", "mean"))
print(S.round(3).to_string()); print(R.assign(bias=R.est - R.injected).groupby("injected").agg(bias=("bias", "median"), coverage=("covered", "mean"), coverage_year=("covered_year", "mean")).round(3))
'''

# ====================================================================================================
# pvtwin/pvtwin.py
# ====================================================================================================
FILES['pvtwin/pvtwin.py'] = r'''
"""pvtwin: a location-agnostic PV digital-twin core.

Three ways to feed it weather:
  * SensorAdapter      - live or logged on-site sensors (GHI required; temperature, RH, DHI, POA optional)
  * OpenMeteoAdapter   - online weather for any latitude/longitude (no sensors needed)
  * NasaPowerAdapter   - online NASA POWER hourly data for any latitude/longitude

The expected power is physics first, data second:
  1. pvlib turns weather + site metadata (location, tilt, azimuth, tracking, technology) into a
     physical expected power y_phys (normalized by nameplate). This works at any site with no training.
  2. A LightGBM model learns only the correction y - y_phys from site-independent physical features,
     so a model trained on some sites can be applied to a new site (zero-shot) and refined with local data.

HealthMonitor then turns measured vs expected power into alarms, PLR, SOH and RUL.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import pvlib
import lightgbm as lgb

GAMMA = {"mono-Si": -0.0040, "poly-Si": -0.0041, "CdTe": -0.0025, "a-Si": -0.0020, "CIGS": -0.0036, "HIT": -0.0029}


@dataclass
class Site:
    name: str
    lat: float
    lon: float
    tz: str
    kwp: float
    technology: str = "poly-Si"
    tilt: float | None = None          # degrees; None -> latitude tilt
    azimuth: float | None = None       # pvlib convention: 0=N, 90=E, 180=S; None -> equator-facing
    tracking: str = "fixed"            # "fixed", "single" (N-S horizontal axis, backtracking) or "dual"
    gcr: float = 0.35
    max_angle: float = 55.0
    altitude: float = 0.0
    losses: float = 0.14               # system losses (wiring, inverter, mismatch, soiling)
    gamma: float | None = None
    temp_model: str = "open_rack_glass_polymer"

    def __post_init__(self):
        if self.tilt is None: self.tilt = round(abs(self.lat), 1)
        if self.azimuth is None: self.azimuth = 180.0 if self.lat >= 0 else 0.0
        if self.gamma is None: self.gamma = GAMMA.get(self.technology, -0.0040)


# ----------------------------------------------------------------------------- weather adapters
STD = ["ghi", "temp", "rh", "dhi", "poa", "wind"]

class SensorAdapter:
    """Standardizes logged or live sensor data. `columns` maps your names to ghi/temp/rh/dhi/poa/wind/power."""
    def __init__(self, site: Site, columns: dict):
        self.site, self.columns = site, columns
        self.buffer: list[dict] = []

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.rename(columns={v: k for k, v in self.columns.items()})
        keep = [c for c in STD + ["power"] if c in out.columns]
        out = out[keep].apply(pd.to_numeric, errors="coerce")
        if out.index.tz is None: out.index = out.index.tz_localize(self.site.tz)
        return out

    def push(self, timestamp, **values) -> pd.DataFrame:
        """Live mode: add one sample (e.g. from MQTT/Modbus) and return the latest buffer as a frame."""
        self.buffer.append({"t": pd.Timestamp(timestamp), **values})
        self.buffer = self.buffer[-2016:]                     # keep about one week of 5-min samples
        df = pd.DataFrame(self.buffer).set_index("t")
        return self.frame(df)


class OpenMeteoAdapter:
    """Online weather for any location. Archive API for history, forecast API for recent and coming days.
    Radiation from Open-Meteo is the mean of the preceding hour, so time stamps are shifted to mid-interval."""
    ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST = "https://api.open-meteo.com/v1/forecast"
    VARS = "shortwave_radiation,diffuse_radiation,temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover"

    def __init__(self, site: Site):
        self.site = site

    def url(self, start: str, end: str, archive: bool = True) -> str:
        base = self.ARCHIVE if archive else self.FORECAST
        return (f"{base}?latitude={self.site.lat}&longitude={self.site.lon}&start_date={start}&end_date={end}"
                f"&hourly={self.VARS}&timezone=GMT")

    def parse(self, js: dict) -> pd.DataFrame:
        h = js["hourly"]
        idx = pd.to_datetime(h["time"]).tz_localize("UTC") - pd.Timedelta(minutes=30)
        df = pd.DataFrame({"ghi": h["shortwave_radiation"], "dhi": h["diffuse_radiation"],
                           "temp": h["temperature_2m"], "rh": h["relative_humidity_2m"],
                           "wind": np.array(h["wind_speed_10m"], dtype=float) / 3.6, "cloud": h["cloud_cover"]}, index=idx)
        return df.tz_convert(self.site.tz)

    def fetch(self, start: str, end: str, archive: bool = True) -> pd.DataFrame:
        import requests
        r = requests.get(self.url(start, end, archive), timeout=60); r.raise_for_status()
        return self.parse(r.json())


class NasaPowerAdapter:
    """Online NASA POWER hourly data (all-sky GHI, 2-m temperature and humidity) for any location."""
    BASE = "https://power.larc.nasa.gov/api/temporal/hourly/point"

    def __init__(self, site: Site):
        self.site = site

    def url(self, start: str, end: str) -> str:
        return (f"{self.BASE}?parameters=ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M&community=RE&longitude={self.site.lon}"
                f"&latitude={self.site.lat}&start={start.replace('-', '')}&end={end.replace('-', '')}&format=JSON&time-standard=UTC")

    def parse(self, js: dict) -> pd.DataFrame:
        p = js["properties"]["parameter"]
        idx = pd.to_datetime(list(p["T2M"].keys()), format="%Y%m%d%H").tz_localize("UTC") + pd.Timedelta(minutes=30)
        df = pd.DataFrame({"ghi": list(p["ALLSKY_SFC_SW_DWN"].values()), "temp": list(p["T2M"].values()),
                           "rh": list(p["RH2M"].values()), "wind": list(p["WS2M"].values())}, index=idx).replace(-999, np.nan)
        return df.tz_convert(self.site.tz)

    def fetch(self, start: str, end: str) -> pd.DataFrame:
        import requests
        r = requests.get(self.url(start, end), timeout=90); r.raise_for_status()
        return self.parse(r.json())


# ----------------------------------------------------------------------------- physics layer
def physics_features(w: pd.DataFrame, site: Site) -> pd.DataFrame:
    """Weather (ghi required; temp, rh, dhi, poa, wind optional) -> physical expected power and features."""
    w = w.copy()
    loc = pvlib.location.Location(site.lat, site.lon, tz=site.tz, altitude=site.altitude)
    sp = loc.get_solarposition(w.index)
    zen, azi = sp["apparent_zenith"], sp["azimuth"]
    cs = loc.get_clearsky(w.index, model="ineichen")
    ghi = w["ghi"].clip(lower=0)
    if "dhi" in w and w["dhi"].notna().any():
        dhi = w["dhi"].clip(lower=0).fillna(pvlib.irradiance.erbs(ghi, zen, w.index)["dhi"])
    else:
        dhi = pvlib.irradiance.erbs(ghi, zen, w.index)["dhi"]
    cosz = np.cos(np.radians(zen)).clip(lower=0.0436)          # avoid blow-up near the horizon
    dni = ((ghi - dhi) / cosz).clip(lower=0, upper=1100)
    if site.tracking == "dual":
        tilt, az = zen.clip(upper=90), azi
    elif site.tracking == "single":
        tr = pvlib.tracking.singleaxis(zen, azi, axis_tilt=0, axis_azimuth=180, max_angle=site.max_angle,
                                       backtrack=True, gcr=site.gcr)
        tilt, az = tr["surface_tilt"].fillna(0), tr["surface_azimuth"].fillna(180)
    else:
        tilt, az = pd.Series(site.tilt, index=w.index), pd.Series(site.azimuth, index=w.index)
    tot = pvlib.irradiance.get_total_irradiance(tilt, az, zen, azi, dni, ghi, dhi,
                                                dni_extra=pvlib.irradiance.get_extra_radiation(w.index),
                                                model="haydavies")
    poa_model = tot["poa_global"].clip(lower=0)
    poa = w["poa"].where(w["poa"].notna(), poa_model) if "poa" in w else poa_model
    temp = w["temp"] if "temp" in w else pd.Series(25.0, index=w.index)
    wind = w["wind"] if "wind" in w else pd.Series(1.0, index=w.index)
    tcell = pvlib.temperature.sapm_cell(poa, temp, wind.fillna(1.0),
                                        **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][site.temp_model])
    y_phys = (poa / 1000 * (1 + site.gamma * (tcell - 25)) * (1 - site.losses)).clip(lower=0)
    aoi = pvlib.irradiance.aoi(tilt, az, zen, azi)
    f = pd.DataFrame({
        "y_phys": y_phys, "poa_k": poa / 1000, "ghi_k": ghi / 1000, "kt": (ghi / cs["ghi"].where(cs["ghi"] > 20)).clip(0, 1.5),
        "diffuse_frac": (dhi / ghi.where(ghi > 20)).clip(0, 1), "tcell": tcell, "temp": temp,
        "rh": w["rh"] if "rh" in w else np.nan, "cos_zenith": np.cos(np.radians(zen)).clip(lower=0),
        "cos_aoi": np.cos(np.radians(aoi)).clip(lower=0), "zenith": zen}, index=w.index)
    return f

# site-independent inputs available from any sensor set or online source (RH is left out: not all sites measure it)
GEN_FEATS = ["y_phys", "poa_k", "ghi_k", "kt", "diffuse_frac", "tcell", "temp", "cos_zenith", "cos_aoi"]


# ----------------------------------------------------------------------------- hybrid model
class HybridModel:
    """Expected normalized power = physics + learned correction (site-independent features)."""
    def __init__(self, **params):
        self.params = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
        self.params.update(params)
        self.model = None

    def fit(self, F: pd.DataFrame, y: pd.Series, init_model=None):
        d = F[GEN_FEATS].assign(y=y).dropna(subset=["y", "y_phys"])
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(d[GEN_FEATS], d["y"] - d["y_phys"], init_model=init_model)
        return self

    def predict(self, F: pd.DataFrame) -> pd.Series:
        base = F["y_phys"]
        if self.model is None: return base.clip(0, 1.2)
        corr = self.model.predict(F[GEN_FEATS])
        return pd.Series(np.clip(base.values + corr, 0, 1.2), index=F.index)


# ----------------------------------------------------------------------------- health layer
@dataclass
class HealthMonitor:
    window: str = "30min"
    far_quantile: float = 0.005
    tau: float | None = None
    eol: float = 0.80

    def calibrate(self, y: pd.Series, yhat_oof: pd.Series):
        self.tau = float(self.smooth(y - yhat_oof).quantile(self.far_quantile))
        return self

    def smooth(self, r: pd.Series) -> pd.Series:
        return r.sort_index().rolling(self.window, min_periods=3, center=True).mean()

    def alarms(self, y: pd.Series, yhat: pd.Series) -> pd.Series:
        return self.smooth(y - yhat) < self.tau

    @staticmethod
    def daily_pi(y, yhat, kt, zenith, min_n=40):
        g = (kt > 0.6) & (zenith < 70) & y.notna() & yhat.notna()
        a, e, n = y[g].resample("D").sum(), yhat[g].resample("D").sum(), y[g].resample("D").count()
        return (a / e).where((n >= min_n) & (e > 0)).dropna()

    @staticmethod
    def yoy_plr(pi: pd.Series, seed=42, n_boot=2000):
        s = pi.copy(); s.index = s.index.tz_localize(None).normalize() if s.index.tz is not None else s.index.normalize()
        prev = s.copy(); prev.index = prev.index + pd.Timedelta(days=365)
        j = pd.concat([s.rename("now"), prev.rename("prev")], axis=1).dropna()
        r = (j["now"] / j["prev"] - 1) * 100
        r = r[r.between(r.quantile(.02), r.quantile(.98))]
        rng = np.random.default_rng(seed)
        boot = [np.median(rng.choice(r.values, len(r))) for _ in range(n_boot)]
        return float(np.median(r)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(r)

    def soh_rul(self, plr, age_years):
        soh = 1 + plr / 100 * age_years
        rul = np.inf if plr >= 0 else max((soh - self.eol) / (-plr / 100), 0.0)
        return soh, rul
'''

# ====================================================================================================
# pvtwin/robust_main.py
# ====================================================================================================
FILES['pvtwin/robust_main.py'] = r'''
"""Robustness of the MAIN model (stacked ensemble) on the 38 systems with online weather: input noise and sensor faults.
Noise (as noise_v2): white noise at 20/10/5/2 dB and AR(1) noise at 2 dB on GHI and temperature.
  - Stacked, clean-trained, raw sensor; Stacked, noise-injection-trained (same weights), raw sensor;
  - fair baseline: LightGBM + online features, noise injection, raw sensor;
  - adaptive twin: stacked (clean) on fused inputs while the sensor weight >= 0.5, otherwise an ensemble of LightGBM + MLP
    with online features (noise injection) on fused inputs.
Faults (as faults_v2): settings selected there on validation (DKASC 5 %/14 d, HKUST 10 %/28 d), reference current or 7 days late.
  - Stacked on the faulty sensor; LightGBM + online features on the faulty sensor; twin = stacked on the repaired sensor."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "estimation_models.py")).read().split("OUTF = ")[0])
exec(open(os.path.join(HERE, "v2common.py")).read())
fsrc = open(os.path.join(HERE, "faults_v2.py")).read()
exec(fsrc[fsrc.index("def faults("):fsrc.index("KINDS =")]); exec(fsrc[fsrc.index("def repair_recal("):fsrc.index("OUTF =")])
KINDS = ["none", "bias -15%", "bias +10%", "drift +1%/month", "spikes", "stuck", "missing"]
SEL = {"DKASC": (0.05, 14), "HKUST": (0.05, 28)}
def stack_fit(F, y, tr):
    itr = np.where(tr)[0]; oof = {m: np.full(len(F), np.nan) for m in MODELS}
    for f in np.array_split(itr, 4):
        trf = tr.copy(); trf[f] = False
        for m, (k, c, mk) in MODELS.items(): oof[m][f] = np.clip(fitpred(k, c, mk, F[trf], y[trf], F.iloc[f]), 0, 1.2)
    A = np.column_stack([oof[m][itr] for m in MODELS]); yv = y.values[itr].astype(float); ok = np.isfinite(A).all(1) & np.isfinite(yv)
    w, _ = nnls(A[ok], yv[ok]); return w / w.sum() if w.sum() > 0 else np.ones(len(MODELS)) / len(MODELS)
def members(Ftr, ytr, w):
    out = []
    for wi, (m, (k, c, mk)) in zip(w, MODELS.items()):
        if wi <= 0: continue
        X = Ftr[c].fillna(0) if k == "dir" else Ftr[c]; out.append((wi, k, c, mk().fit(X, (ytr - Ftr.y_phys) if k == "res" else ytr)))
    return out
def spred(M, G):
    p = np.zeros(len(G))
    for wi, k, c, m in M:
        X = G[c].fillna(0) if k == "dir" else G[c]; p += wi * np.clip(np.asarray(m.predict(X)) + (G.y_phys.values if k == "res" else 0), 0, 1.2)
    return np.clip(p, 0, 1.2)
def lgbo(): return lgb.LGBMRegressor(**LG2)
def mlpo(): return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42))
rows = []; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if key[0] not in _ONL: continue
    W, sites, y = d["W"], d["sites"], d["y"]
    F0 = addcal(feats(W, sites)); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    if F0.index[tr].dayofyear.nunique() < 330: F0[["ds", "dc"]] = 0.0
    cal = F0[["ds", "dc"]]
    def FE(Wx): F = feats(Wx, sites).join(cal); return with_online(F, Wo)
    day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
    src, Wo, ref = pick_online(key[0], W, tr); F0 = with_online(F0, Wo)
    w = stack_fit(F0, y, tr); Mc = members(F0[tr], y[tr], w)
    rng = np.random.default_rng(1000 + i); Wn = add_noise2(W, day, rng.uniform(2, 20, len(W)), rng); Fn = FE(Wn)
    Fa = pd.concat([F0[tr], Fn[tr]]); ya = pd.concat([y[tr], y[tr]]); oka = Fa[["y_phys", "ghi_k", "temp"]].notna().all(axis=1)
    Mn = members(Fa[oka], ya[oka], w)
    okb = Fa[BBO].notna().all(axis=1); lo_ = lgbo().fit(Fa[BBO][okb], ya[okb]); mo_ = mlpo().fit(Fa[BBO][okb], ya[okb])
    oens = lambda G: (lo_.predict(G[BBO]) + mo_.predict(G[BBO].fillna(0))) / 2
    yte = y[te].values
    tests = [("clean", "clean", W)] + [("white", s, add_noise2(W, day, s, np.random.default_rng(10 * s + 77 * i))) for s in SNRS] + \
            [("AR(1) 0.9", 2, add_noise2(W, day, 2, np.random.default_rng(502 + 77 * i), rho=0.9))]
    for nt, s, Wt in tests:
        Fr = FE(Wt)[te]; Wf, wts = fuse(Wt, Wo, ref); Ff = FE(Wf)[te]; wg = wts["ghi"].values[te]
        pc = spred(Mc, Ff)
        R = {"Stacked, raw sensor": spred(Mc, Fr), "Stacked + NI, raw sensor": spred(Mn, Fr), "LightGBM + online features + NI": lo_.predict(Fr[BBO]),
             "Adaptive twin (stacked)": np.where(wg >= 0.5, pc, oens(Ff))}
        for n, p in R.items(): rows.append(dict(exp="noise", site=key[0], system=key[1], model=n, noise=nt, snr=s, nRMSE=nrmse(p, yte)))
    # sensor faults
    thr, win = SEL[key[0]]; r0 = ref["ghi"][0]; idx = F0.index[te]
    for kind in KINDS:
        Wk = faults(W, idx, kind, np.random.default_rng(31 + i)) if kind != "none" else W
        Fk = FE(Wk); G = Fk[te]
        pr = pd.Series(spred(Mc, G.fillna(0) if kind == "missing" else G), index=idx)
        if kind == "missing": pr = pr.where(G.ghi_k.notna())
        po = pd.Series(np.clip(lo_.predict(G[BBO]), 0, 1.2), index=idx)
        for n, p in [("Stacked, faulty sensor", pr), ("LightGBM + online features, faulty sensor", po)]:
            e = (p - y[te]).dropna(); rows.append(dict(exp="faults", site=key[0], system=key[1], model=n, fault=kind, lag=0, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), coverage=len(e) / len(idx)))
        for lag in (0, 7):
            Wf, bad, corr = repair_recal(Wk, Wo, r0, Fk, thr, win, lag); p = pd.Series(spred(Mc, FE(Wf)[te]), index=idx)
            e = (p - y[te]).dropna(); rows.append(dict(exp="faults", site=key[0], system=key[1], model="Twin (stacked, repaired sensor)", fault=kind, lag=lag, nRMSE=float(np.sqrt((e ** 2).mean()) * 100), coverage=len(e) / len(idx)))
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(f"{OUT}/robust_main.csv", index=False)
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/robust_main.csv", index=False); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/robust_v3.py
# ====================================================================================================
FILES['pvtwin/robust_v3.py'] = r'''
"""Robustness of the FULL twin.
 * Every model gets the same hourly self-tuning (global 7-day factor) - raw-sensor ensemble, online-feature baseline, twin.
 * Full twin = repair + recalibration -> noise-weighted fusion -> model switching (tau per site) -> self-tuning.
 * Recalibration candidates (selected on the validation period with faults injected, self-tuning included):
   repair only; plain 5 %/14 d; persistent 5 %/14 d and 5 %/28 d (rescaling switches on only after the daily ratio has
   stayed outside the band for 5 consecutive days and off after 5 days inside half the band; causal).
 * Reference: DKASC - the previous-day NWP forecast (available in real time) and, for comparison, NASA POWER;
   HKUST - NASA POWER (archive; latency discussed in the paper).
 * Conditions: clean; faults (offsets, drift, spikes, frozen, gaps) and realistic sensor errors (soiling of the
   pyranometer, morning shading, cosine/tilt error, 1-h timestamp shift, burst dropouts); noise 10, 5, 2 dB, 2 dB AR(1).
 * Ablation (E3): physics + scale; stacked; + self-tuning; + repair; + recalibration; + fusion; + switching.
Hourly predictions of the main variants are saved for the day-block bootstrap."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "robust_main.py")).read().split("rows = []; t0 = time.time()")[0])
fsrc = open(os.path.join(HERE, "forecast_v1.py")).read(); exec(fsrc[fsrc.index("NWP_FILES ="):fsrc.index("def load_nwp(")])
TAU = {"DKASC": 0.3, "HKUST": 0.95}
def tune(p, yv, valid):
    use = (p > 0.1) & yv.notna() & valid
    num = yv.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def recal(Wk, Wo, r0, Fk, thr, win, persist=0):
    gk = Wk["ghi"] / 1000; go = Wo["ghi"] / 1000 * r0
    spike = (Fk.kt > 1.25) & (gk * (1 - 1 / Fk.kt.clip(lower=1e-3)) > 0.2)
    flat = (gk.rolling(3, min_periods=3).std() < 1e-6) & (Fk.cos_zenith > 0.2)
    bad = gk.isna() | spike | flat; gc = gk.where(~bad)
    corr = pd.Series(1.0, index=gk.index)
    if thr is not None:
        both = gc.notna() & go.notna() & (go > 0.05)
        rr = gc.where(both, 0).rolling(24 * win, min_periods=48).sum() / go.where(both, 0).rolling(24 * win, min_periods=48).sum()
        if not persist:
            corr = (1 / rr).where((rr - 1).abs() > thr, 1.0).fillna(1.0)
        else:
            dev = (rr.resample("D").last() - 1).abs()                      # end-of-day ratio deviation
            on = False; cnt_out = cnt_in = 0; state = {}
            for d_, v in dev.items():
                state[d_ + pd.Timedelta(days=1)] = on                     # decision applies to the NEXT day (causal)
                if not np.isfinite(v): continue
                cnt_out = cnt_out + 1 if v > thr else 0; cnt_in = cnt_in + 1 if v < thr / 2 else 0
                if not on and cnt_out >= persist: on = True
                elif on and cnt_in >= persist: on = False
            act = pd.Series(state).reindex(gk.index.normalize()).fillna(False).values
            corr = pd.Series(np.where(act, (1 / rr).fillna(1.0).values, 1.0), index=gk.index)
    fix = (gc * corr).where(~bad, go); Wf = Wk.copy(); Wf["ghi"] = (fix * 1000).values
    return Wf, bad, corr
def faults_x(W, idx, kind, rng, F):
    if kind in KINDS: return faults(W, idx, kind, rng) if kind != "none" else W
    X = W.copy(); g = X["ghi"].copy(); loc = g.index.get_indexer(idx)
    if kind == "soiling": dd = (idx - idx[0]).days.values; g.iloc[loc] = g.iloc[loc] * (1 - 0.003 * (dd % 30))       # up to -9 %, cleaned monthly
    elif kind == "shading": h = idx.hour; m = h < 10; g.iloc[loc[m]] = g.iloc[loc[m]] * 0.4                             # morning shading of the sensor
    elif kind == "cosine": cz = F.cos_zenith.reindex(idx).clip(lower=0.05).values; g.iloc[loc] = g.iloc[loc] * (1 + 0.15 * (1 - cz))   # tilt/cosine error
    elif kind == "time shift": g.iloc[loc] = g.shift(1).iloc[loc]                                                        # logger clock 1 h late
    elif kind == "dropouts":
        days = pd.Index(idx.normalize().unique()); st = rng.choice(len(days) - 3, 10, replace=False)
        for s_ in st: g[(g.index.normalize() >= days[s_]) & (g.index.normalize() < days[s_] + pd.Timedelta(days=3))] = np.nan
    X["ghi"] = g; return X
FKINDS = KINDS + ["soiling", "shading", "cosine", "time shift", "dropouts"]
NOISE = [("10 dB", 10, 0.0), ("5 dB", 5, 0.0), ("2 dB", 2, 0.0), ("2 dB AR", 2, 0.9)]
CANDS = [("repair only", None, None, 0), ("plain 5%/14 d", 0.05, 14, 0), ("persist 5%/14 d", 0.05, 14, 5), ("persist 5%/28 d", 0.05, 28, 5)]
VALK = ["none", "bias -15%", "bias +10%", "drift +1%/month", "spikes", "stuck", "missing", "soiling", "shading"]
def nr(p, y): e = (p - y).dropna(); return float(np.sqrt((e ** 2).mean()) * 100)
def mon(p, y):
    D = pd.DataFrame({"p": p, "y": y}).dropna(); g = D.groupby(D.index.to_period("M")); n = g.size(); M = g.sum()[n >= 150]
    return float((M.p - M.y).abs().mean() / M.y.mean() * 100) if len(M) else np.nan
OUTR = f"{OUT}/robust_v3.csv"; OUTP = f"{OUT}/robust_v3_pred.pkl"
rows = []; PRED = {}; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if key[0] not in _ONL: continue
    W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
    F0 = addcal(feats(W, sites)); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    if F0.index[tr].dayofyear.nunique() < 330: F0[["ds", "dc"]] = 0.0
    cal = F0[["ds", "dc"]]; tend = F0.index[tr].max(); va = tr & (F0.index > tend - pd.Timedelta(days=56)); trf = tr & ~va
    day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
    refs = ["NASA POWER"]
    if key[0] == "DKASC":
        refs = ["NWP (live)", "NASA POWER"]
        nwp = _read_om(NWP_FILES["bm"], W.index.tz).reindex(W.index)
        W_nwp = pd.DataFrame({"ghi": nwp["shortwave_radiation_previous_day1"], "temp": nwp["temperature_2m_previous_day1"], "wind": np.nan}, index=W.index)
    for refname in refs:
        for stage, TR, EV in [("val", trf, va), ("test", tr, te)]:
            if refname == "NASA POWER": src, Wo, ref = pick_online(key[0], W, TR)
            else: Wo = W_nwp; ref = learn_ref(W, Wo, TR)
            r0 = ref["ghi"][0]; FE = lambda Wx: with_online(feats(Wx, sites).join(cal), Wo)
            Fc = with_online(F0, Wo); idx = F0.index[EV]; yev = y[EV]
            allm = pd.Series(TR | EV, index=F0.index); hist_idx = F0.index[TR]
            w = stack_fit(Fc, y, TR); Mc = members(Fc[TR], y[TR], w)
            rng = np.random.default_rng(1000 + i); Fn = FE(add_noise2(W, day, rng.uniform(2, 20, len(W)), rng))
            Fa = pd.concat([Fc[TR], Fn[TR]]); ya = pd.concat([y[TR], y[TR]]); okb = Fa[BBO].notna().all(axis=1)
            lo_ = lgbo().fit(Fa[BBO][okb], ya[okb]); mo_ = mlpo().fit(Fa[BBO][okb], ya[okb])
            # predictions on the (clean) history, for the self-tuning factor at the start of the evaluation period
            ph_stack = pd.Series(spred(Mc, Fc[TR]), index=hist_idx); Fh = Fc[TR]
            ph_rob = pd.Series(np.clip((lo_.predict(Fh[BBO].fillna(0)) + mo_.predict(Fh[BBO].fillna(0))) / 2, 0, 1.2), index=hist_idx)
            ph_bl = pd.Series(np.clip(lo_.predict(Fh[BBO]), 0, 1.2), index=hist_idx)
            def st(hist, pe):                       # self-tuned series over the evaluation period
                s_ = pd.concat([hist, pe]).sort_index(); return tune(s_, y.reindex(s_.index), pd.Series(True, index=s_.index)).reindex(pe.index)
            def twin(Wk, Fk, thr, win, per, steps=False):
                out = {}
                Wf, bad, corr = recal(Wk, Wo, r0, Fk, thr, win, per)
                if steps:
                    Wr, _, _ = recal(Wk, Wo, r0, Fk, None, None, 0)
                    out["+ repair"] = pd.Series(spred(Mc, FE(Wr)[EV]), index=idx)
                    out["+ recalibration"] = pd.Series(spred(Mc, FE(Wf)[EV]), index=idx)
                Wfu, wts = fuse(Wf, Wo, ref); Ff = FE(Wfu)[EV]; pc = pd.Series(spred(Mc, Ff), index=idx)
                if steps: out["+ fusion"] = pc
                pr = pd.Series(np.clip((lo_.predict(Ff[BBO].fillna(0)) + mo_.predict(Ff[BBO].fillna(0))) / 2, 0, 1.2), index=idx)
                wg = wts["ghi"].reindex(idx).fillna(1.0)
                out["twin"] = pc.where(wg >= TAU[key[0]], pr)
                return out, float((corr[idx] != 1).mean()), float(bad[idx].mean())
            conds = [(kd, None) for kd in (VALK if stage == "val" else FKINDS)] + ([] if stage == "val" else [(n_, (s_, rho)) for n_, s_, rho in NOISE])
            for cname, nz in conds:
                rg = np.random.default_rng(31 + i + (0 if stage == "test" else 1000))
                if nz is None: Wk = faults_x(W, idx, cname, rg, F0)
                else:
                    s_, rho = nz; Wn = add_noise2(W, day, s_, np.random.default_rng(10 * s_ + 77 * i + (5 if rho else 0)), rho=rho)
                    Wk = W.copy(); Wk.loc[idx, ["ghi", "temp"]] = Wn.loc[idx, ["ghi", "temp"]]
                Fk = FE(Wk); G = Fk[EV]
                res = {}
                if stage == "test":
                    praw = pd.Series(spred(Mc, G.fillna(0) if cname in ("missing", "dropouts") else G), index=idx)
                    if cname in ("missing", "dropouts"): praw = praw.where(G.ghi_k.notna())
                    res["Physics + scale"] = (k * G.y_phys).clip(0, 1.2)
                    res["Stacked, raw sensor (static)"] = praw
                    res["Stacked, raw sensor"] = st(ph_stack, praw)
                    res["LightGBM + online features"] = st(ph_bl, pd.Series(np.clip(lo_.predict(G[BBO]), 0, 1.2), index=idx))
                for cn, thr, win, per in CANDS:
                    out, frac_recal, frac_bad = twin(Wk, Fk, thr, win, per, steps=(stage == "test"))
                    res[f"Twin [{cn}]"] = st(ph_stack, out["twin"])
                    if stage == "test":
                        for s2 in ["+ repair", "+ recalibration", "+ fusion"]: res[f"Ablation {s2} [{cn}]"] = st(ph_stack, out[s2])
                    rows.append(dict(stage=stage, ref=refname, site=key[0], system=key[1], cond=cname, model=f"Twin [{cn}] recal share", nRMSE=frac_recal, monthly=frac_bad))
                for mname, p in res.items():
                    m_ = p.notna(); rows.append(dict(stage=stage, ref=refname, site=key[0], system=key[1], cond=cname, model=mname, nRMSE=nr(p, yev), monthly=mon(p[m_], yev[m_]), coverage=float(m_.mean())))
                    if stage == "test" and not mname.startswith("Ablation"): PRED[(refname, key[0], key[1], cname, mname)] = p.astype("float32")
        print(i, key, refname, round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(OUTR, index=False)
    if i % 5 == 0: pd.to_pickle(PRED, OUTP)
pd.DataFrame(rows).to_csv(OUTR, index=False); pd.to_pickle(PRED, OUTP); print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/robust_v3c.py
# ====================================================================================================
FILES['pvtwin/robust_v3c.py'] = r'''
"""Robustness of the FULL twin.
 * Every model gets the same hourly self-tuning (global 7-day factor) - raw-sensor ensemble, online-feature baseline, twin.
 * Full twin = repair + recalibration -> noise-weighted fusion -> model switching (tau per site) -> self-tuning.
 * Recalibration candidates (selected on the validation period with faults injected, self-tuning included):
   repair only; plain 5 %/14 d; persistent 5 %/14 d and 5 %/28 d (rescaling switches on only after the daily ratio has
   stayed outside the band for 5 consecutive days and off after 5 days inside half the band; causal).
 * Reference: DKASC - the previous-day NWP forecast (available in real time) and, for comparison, NASA POWER;
   HKUST - NASA POWER (archive; latency discussed in the paper).
 * Conditions: clean; faults (offsets, drift, spikes, frozen, gaps) and realistic sensor errors (soiling of the
   pyranometer, morning shading, cosine/tilt error, 1-h timestamp shift, burst dropouts); noise 10, 5, 2 dB, 2 dB AR(1).
 * Ablation (E3): physics + scale; stacked; + self-tuning; + repair; + recalibration; + fusion; + switching.
Hourly predictions of the main variants are saved for the day-block bootstrap."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "robust_main.py")).read().split("rows = []; t0 = time.time()")[0])
fsrc = open(os.path.join(HERE, "forecast_v1.py")).read(); exec(fsrc[fsrc.index("NWP_FILES ="):fsrc.index("def load_nwp(")])

# ---- speed-up: sun position and clear-sky irradiance depend only on the time index and the location, not on the
# (faulty or noisy) weather, so they are cached; results are identical to the uncached computation.
import pvlib as _pv
_SPC, _CSC = {}, {}
_gsp, _gcs = _pv.location.Location.get_solarposition, _pv.location.Location.get_clearsky
def _key(self, times): return (round(self.latitude, 6), round(self.longitude, 6), self.altitude, len(times), times[0].value, times[-1].value, str(times.tz))
def _sp(self, times, *a, **k):
    kk = _key(self, times) + (str(a), str(sorted(k.items())))
    if kk not in _SPC: _SPC[kk] = _gsp(self, times, *a, **k)
    return _SPC[kk].copy()
def _cs(self, times, *a, **k):
    kk = _key(self, times) + (str(a), str(sorted(k.items())))
    if kk not in _CSC: _CSC[kk] = _gcs(self, times, *a, **k)
    return _CSC[kk].copy()
_pv.location.Location.get_solarposition = _sp; _pv.location.Location.get_clearsky = _cs

if os.environ.get("MAIN") == "et":
    # main learner selected on the forward-chained validation fold: physics-residual Extra Trees (single learner)
    MODELS = {"Hybrid + time (Extra Trees)": MODELS["Hybrid + time (Extra Trees)"]}
    def stack_fit(F, y, tr): return np.array([1.0])
TAU = {"DKASC": 0.3, "HKUST": 0.95}
def tune(p, yv, valid):
    use = (p > 0.1) & yv.notna() & valid
    num = yv.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def recal(Wk, Wo, r0, Fk, thr, win, persist=0):
    gk = Wk["ghi"] / 1000; go = Wo["ghi"] / 1000 * r0
    spike = (Fk.kt > 1.25) & (gk * (1 - 1 / Fk.kt.clip(lower=1e-3)) > 0.2)
    flat = (gk.rolling(3, min_periods=3).std() < 1e-6) & (Fk.cos_zenith > 0.2)
    bad = gk.isna() | spike | flat; gc = gk.where(~bad)
    corr = pd.Series(1.0, index=gk.index)
    if thr is not None:
        both = gc.notna() & go.notna() & (go > 0.05)
        rr = gc.where(both, 0).rolling(24 * win, min_periods=48).sum() / go.where(both, 0).rolling(24 * win, min_periods=48).sum()
        if not persist:
            corr = (1 / rr).where((rr - 1).abs() > thr, 1.0).fillna(1.0)
        else:
            dev = (rr.resample("D").last() - 1).abs()                      # end-of-day ratio deviation
            on = False; cnt_out = cnt_in = 0; state = {}
            for d_, v in dev.items():
                state[d_ + pd.Timedelta(days=1)] = on                     # decision applies to the NEXT day (causal)
                if not np.isfinite(v): continue
                cnt_out = cnt_out + 1 if v > thr else 0; cnt_in = cnt_in + 1 if v < thr / 2 else 0
                if not on and cnt_out >= persist: on = True
                elif on and cnt_in >= persist: on = False
            act = pd.Series(state).reindex(gk.index.normalize()).fillna(False).values
            corr = pd.Series(np.where(act, (1 / rr).fillna(1.0).values, 1.0), index=gk.index)
    fix = (gc * corr).where(~bad, go); Wf = Wk.copy(); Wf["ghi"] = (fix * 1000).values
    return Wf, bad, corr
def faults_x(W, idx, kind, rng, F):
    if kind in KINDS: return faults(W, idx, kind, rng) if kind != "none" else W
    X = W.copy(); g = X["ghi"].copy(); loc = g.index.get_indexer(idx)
    if kind == "soiling": dd = (idx - idx[0]).days.values; g.iloc[loc] = g.iloc[loc] * (1 - 0.003 * (dd % 30))       # up to -9 %, cleaned monthly
    elif kind == "shading": h = idx.hour; m = h < 10; g.iloc[loc[m]] = g.iloc[loc[m]] * 0.4                             # morning shading of the sensor
    elif kind == "cosine": cz = F.cos_zenith.reindex(idx).clip(lower=0.05).values; g.iloc[loc] = g.iloc[loc] * (1 + 0.15 * (1 - cz))   # tilt/cosine error
    elif kind == "time shift": g.iloc[loc] = g.shift(1).iloc[loc]                                                        # logger clock 1 h late
    elif kind == "dropouts":
        days = pd.Index(idx.normalize().unique()); st = rng.choice(len(days) - 3, 10, replace=False)
        for s_ in st: g[(g.index.normalize() >= days[s_]) & (g.index.normalize() < days[s_] + pd.Timedelta(days=3))] = np.nan
    X["ghi"] = g; return X
FKINDS = KINDS + ["soiling", "shading", "cosine", "time shift", "dropouts"]
NOISE = [("10 dB", 10, 0.0), ("5 dB", 5, 0.0), ("2 dB", 2, 0.0), ("2 dB AR", 2, 0.9)]
CANDS = [("repair only", None, None, 0), ("plain 5%/14 d", 0.05, 14, 0), ("persist 5%/14 d", 0.05, 14, 5), ("persist 5%/28 d", 0.05, 28, 5)]
VALK = ["none", "bias -15%", "bias +10%", "drift +1%/month", "spikes", "stuck", "missing", "soiling", "shading"]
def nr(p, y): e = (p - y).dropna(); return float(np.sqrt((e ** 2).mean()) * 100)
def mon(p, y):
    D = pd.DataFrame({"p": p, "y": y}).dropna(); g = D.groupby(D.index.to_period("M")); n = g.size(); M = g.sum()[n >= 150]
    return float((M.p - M.y).abs().mean() / M.y.mean() * 100) if len(M) else np.nan
START = int(os.environ.get("START", "0")); END = int(os.environ.get("END", "999")); TAG = os.environ.get("TAG", "c"); OUTR = f"{OUT}/robust_v3_{TAG}.csv"; OUTP = f"{OUT}/robust_v3_{TAG}_pred.pkl"
rows = []; PRED = {}; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if key[0] not in _ONL or i < START or i >= END: continue
    W, sites, y = d["W"], d["sites"], d["y"]; k = d.get("k", 1.0)
    F0 = addcal(feats(W, sites)); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    if F0.index[tr].dayofyear.nunique() < 330: F0[["ds", "dc"]] = 0.0
    cal = F0[["ds", "dc"]]; tend = F0.index[tr].max(); va = tr & (F0.index > tend - pd.Timedelta(days=56)); trf = tr & ~va
    day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
    refs = ["NASA POWER"]
    if key[0] == "DKASC":
        refs = ["NWP (live)", "NASA POWER"]
        nwp = _read_om(NWP_FILES["bm"], W.index.tz).reindex(W.index)
        W_nwp = pd.DataFrame({"ghi": nwp["shortwave_radiation_previous_day1"], "temp": nwp["temperature_2m_previous_day1"], "wind": np.nan}, index=W.index)
    for refname in refs:
        for stage, TR, EV in [("val", trf, va), ("test", tr, te)]:
            if refname == "NASA POWER": src, Wo, ref = pick_online(key[0], W, TR)
            else: Wo = W_nwp; ref = learn_ref(W, Wo, TR)
            r0 = ref["ghi"][0]; FE = lambda Wx: with_online(feats(Wx, sites).join(cal), Wo)
            Fc = with_online(F0, Wo); idx = F0.index[EV]; yev = y[EV]
            allm = pd.Series(TR | EV, index=F0.index); hist_idx = F0.index[TR]
            w = stack_fit(Fc, y, TR); Mc = members(Fc[TR], y[TR], w)
            rng = np.random.default_rng(1000 + i); Fn = FE(add_noise2(W, day, rng.uniform(2, 20, len(W)), rng))
            Fa = pd.concat([Fc[TR], Fn[TR]]); ya = pd.concat([y[TR], y[TR]]); okb = Fa[BBO].notna().all(axis=1)
            lo_ = lgbo().fit(Fa[BBO][okb], ya[okb]); mo_ = mlpo().fit(Fa[BBO][okb], ya[okb])
            # predictions on the (clean) history, for the self-tuning factor at the start of the evaluation period
            ph_stack = pd.Series(spred(Mc, Fc[TR]), index=hist_idx); Fh = Fc[TR]
            ph_rob = pd.Series(np.clip((lo_.predict(Fh[BBO].fillna(0)) + mo_.predict(Fh[BBO].fillna(0))) / 2, 0, 1.2), index=hist_idx)
            ph_bl = pd.Series(np.clip(lo_.predict(Fh[BBO]), 0, 1.2), index=hist_idx)
            def st(hist, pe):                       # self-tuned series over the evaluation period
                s_ = pd.concat([hist, pe]).sort_index(); return tune(s_, y.reindex(s_.index), pd.Series(True, index=s_.index)).reindex(pe.index)
            def twin(Wk, Fk, thr, win, per, steps=False):
                out = {}
                Wf, bad, corr = recal(Wk, Wo, r0, Fk, thr, win, per)
                if steps:
                    Wr, _, _ = recal(Wk, Wo, r0, Fk, None, None, 0)
                    out["+ repair"] = pd.Series(spred(Mc, FE(Wr)[EV]), index=idx)
                    out["+ recalibration"] = pd.Series(spred(Mc, FE(Wf)[EV]), index=idx)
                Wfu, wts = fuse(Wf, Wo, ref); Ff = FE(Wfu)[EV]; pc = pd.Series(spred(Mc, Ff), index=idx)
                if steps: out["+ fusion"] = pc
                pr = pd.Series(np.clip((lo_.predict(Ff[BBO].fillna(0)) + mo_.predict(Ff[BBO].fillna(0))) / 2, 0, 1.2), index=idx)
                wg = wts["ghi"].reindex(idx).fillna(1.0)
                out["twin"] = pc.where(wg >= TAU[key[0]], pr)
                return out, float((corr[idx] != 1).mean()), float(bad[idx].mean())
            conds = [(kd, None) for kd in (VALK if stage == "val" else FKINDS)] + ([] if stage == "val" else [(n_, (s_, rho)) for n_, s_, rho in NOISE])
            for cname, nz in conds:
                rg = np.random.default_rng(31 + i + (0 if stage == "test" else 1000))
                if nz is None: Wk = faults_x(W, idx, cname, rg, F0)
                else:
                    s_, rho = nz; Wn = add_noise2(W, day, s_, np.random.default_rng(10 * s_ + 77 * i + (5 if rho else 0)), rho=rho)
                    Wk = W.copy(); Wk.loc[idx, ["ghi", "temp"]] = Wn.loc[idx, ["ghi", "temp"]]
                Fk = FE(Wk); G = Fk[EV]
                res = {}
                if stage == "test":
                    praw = pd.Series(spred(Mc, G.fillna(0) if cname in ("missing", "dropouts") else G), index=idx)
                    if cname in ("missing", "dropouts"): praw = praw.where(G.ghi_k.notna())
                    res["Physics + scale"] = (k * G.y_phys).clip(0, 1.2)
                    res["Stacked, raw sensor (static)"] = praw
                    res["Stacked, raw sensor"] = st(ph_stack, praw)
                    res["LightGBM + online features"] = st(ph_bl, pd.Series(np.clip(lo_.predict(G[BBO]), 0, 1.2), index=idx))
                for cn, thr, win, per in CANDS:
                    out, frac_recal, frac_bad = twin(Wk, Fk, thr, win, per, steps=(stage == "test"))
                    res[f"Twin [{cn}]"] = st(ph_stack, out["twin"])
                    if stage == "test":
                        for s2 in ["+ repair", "+ recalibration", "+ fusion"]: res[f"Ablation {s2} [{cn}]"] = st(ph_stack, out[s2])
                    rows.append(dict(stage=stage, ref=refname, site=key[0], system=key[1], cond=cname, model=f"Twin [{cn}] recal share", nRMSE=frac_recal, monthly=frac_bad))
                for mname, p in res.items():
                    m_ = p.notna(); rows.append(dict(stage=stage, ref=refname, site=key[0], system=key[1], cond=cname, model=mname, nRMSE=nr(p, yev), monthly=mon(p[m_], yev[m_]), coverage=float(m_.mean())))
                    if stage == "test" and not mname.startswith("Ablation"): PRED[(refname, key[0], key[1], cname, mname)] = p.astype("float32")
        print(i, key, refname, round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(OUTR, index=False)
    pd.to_pickle(PRED, OUTP)
pd.DataFrame(rows).to_csv(OUTR, index=False); pd.to_pickle(PRED, OUTP); print("done", round(time.time() - t0))
'''

# ====================================================================================================
# pvtwin/robustness.py
# ====================================================================================================
FILES['pvtwin/robustness.py'] = r'''
"""Robustness experiments (hourly, three sites, on-site weather):
 1. stronger accuracy baselines: PVUSA regression, MLP, black-box LightGBM without physics (local and unseen-site)
 2. ablations: scale-calibration window (1-28 days), learning curve (2-52 weeks), transfer without scale
 3. split-conformal prediction intervals at a new site (calibration on weeks 9-16)
 4. detection of REAL inverter outages in BR-PVGen (labels from inverter-level data), against baselines
 5. compute cost of training and inference."""
import os, sys, time, warnings, json, tracemalloc, pickle, platform
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); SOLAR = os.path.dirname(HERE)
sys.path.insert(0, HERE); os.chdir(SOLAR)
from pvtwin import HybridModel, GEN_FEATS
import lightgbm as lgb
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
t0 = time.time(); OUT = "paper_out/generic"
SYS = pd.read_pickle(f"{OUT}/sys_onsite.pkl")
for d in SYS.values():
    h = d["F"].index.hour + d["F"].index.minute / 60
    d["F"]["hs"], d["F"]["hc"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
BB = ["ghi_k", "temp", "kt", "cos_zenith", "hs", "hc"]          # black box: raw weather + clock, no physics
LGBP = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=1)

def mask(d, per):
    F, y = d["F"], d["y"]; a, b = per
    t = (F.index >= pd.Timestamp(a, tz=F.index.tz)) & (F.index < pd.Timestamp(b, tz=F.index.tz) + pd.Timedelta(days=1))
    return t & (F["zenith"] < 85).values & F[["y_phys", "ghi_k", "temp"]].notna().all(axis=1).values & y.notna().values

def pool(keys, max_rows=120000):
    Fs, ys = [], []
    for k in keys:
        d = SYS[k]; m = mask(d, d["train"]); Fs.append(d["F"][m]); ys.append(d["y"][m] / d["k"])
    F, y = pd.concat(Fs), pd.concat(ys)
    if len(F) > max_rows:
        i = np.random.default_rng(42).choice(len(F), max_rows, replace=False); F, y = F.iloc[i], y.iloc[i]
    return F, y

def nrmse(p, y):
    e = (pd.Series(p, index=y.index) - y).dropna(); yy = y[e.index]
    return float(np.sqrt((e ** 2).mean()) * 100), float(1 - (e ** 2).sum() / ((yy - yy.mean()) ** 2).sum())

def scale(d, days):
    F, y = d["F"], d["y"]; tr = mask(d, d["train"]); start = F.index[tr].min()
    for dd in sorted({days, 7, 14, 28}):
        if dd < days: continue
        m = tr & (F.index < start + pd.Timedelta(days=dd)) & (F["kt"] > 0.5).values & (F["zenith"] < 70).values & (F["y_phys"] > 0.1).values
        if m.sum() >= 5: return float(np.median(y[m] / F["y_phys"][m]))
    return 1.0

class BlackBox:
    def __init__(self, **kw): self.p = {**LGBP, **kw}
    def fit(self, F, y, init_model=None):
        d = F[BB].assign(y=y).dropna(subset=["y"]); self.m = lgb.LGBMRegressor(**self.p).fit(d[BB], d["y"], init_model=init_model); return self
    def predict(self, F): return np.clip(self.m.predict(F[BB]), 0, 1.2)

def pvusa(F, y):
    X = lambda F: np.c_[F.poa_k, F.poa_k ** 2, F.poa_k * F.temp]
    lr = LinearRegression(fit_intercept=False).fit(X(F), y)
    return lambda G: np.clip(lr.predict(X(G)), 0, 1.2)

def mlp(F, y):
    m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)).fit(F[GEN_FEATS].fillna(0), y)
    return lambda G: np.clip(m.predict(G[GEN_FEATS].fillna(0)), 0, 1.2)

sites = sorted({k[0] for k in SYS})
LOSO = {s: HybridModel(n_jobs=1).fit(*pool([k for k in SYS if k[0] != s])) for s in sites}
LOSO_BB = {}
for s in sites:
    F, y = pool([k for k in SYS if k[0] != s]); LOSO_BB[s] = BlackBox().fit(F, y)
print("LOSO models", round(time.time() - t0), "s", flush=True)

rows, conf, store = [], [], {}
def add(k, method, p, yte, weeks=None):
    e, r2 = nrmse(p, yte); rows.append(dict(site=k[0], system=k[1], method=method, weeks=weeks, nRMSE=e, R2=r2))

ONLY_DET = os.environ.get("ONLY_DET") == "1"
for i, (k, d) in enumerate(SYS.items()):
    if ONLY_DET and k[0] != "BR-PVGen": continue
    F, y = d["F"], d["y"]; tr, te = mask(d, d["train"]), mask(d, d["test"])
    if ONLY_DET:
        start = F.index[tr].min(); loc = tr & (F.index < start + pd.Timedelta(weeks=8)); cm = tr & (F.index >= start + pd.Timedelta(weeks=8)) & (F.index < start + pd.Timedelta(weeks=16))
        if loc.sum() < 30 or cm.sum() < 100: continue
        ft = HybridModel(n_estimators=150, learning_rate=0.03, min_child_samples=10, n_jobs=1).fit(F[loc], y[loc], init_model=LOSO[k[0]].model)
        store[k] = dict(cm=cm, te=te, loc=loc, ft=ft, bb=BlackBox(min_child_samples=10).fit(F[loc], y[loc]), k=d["k"]); continue
    Fte, yte = F[te], y[te]; start = F.index[tr].min(); kk = d["k"]
    # (a) calibration window ablation (physics + scale)
    for days in (1, 3, 7, 14, 28):
        add(k, f"Physics + scale ({days} d)", (scale(d, days) * Fte.y_phys).clip(0, 1.2), yte, days / 7)
    # (b) unseen-site variants
    add(k, "Unseen hybrid, no scale", LOSO[k[0]].predict(Fte), yte)
    add(k, "Unseen hybrid + scale", (kk * LOSO[k[0]].predict(Fte)).clip(0, 1.2), yte)
    add(k, "Unseen black box + scale", np.clip(kk * LOSO_BB[k[0]].predict(Fte), 0, 1.2), yte)
    # (c) learning curve and baselines
    for wk in (2, 4, 8, 16, 26, 52):
        loc = tr & (F.index < start + pd.Timedelta(weeks=wk)) if wk < 52 else tr
        if loc.sum() < 30: continue
        mc = 10 if wk < 52 else 50
        hyb = HybridModel(min_child_samples=mc, n_jobs=1).fit(F[loc], y[loc]); add(k, "Local hybrid", hyb.predict(Fte), yte, wk)
        ft = HybridModel(n_estimators=150, learning_rate=0.03, min_child_samples=10, n_jobs=1).fit(F[loc], y[loc], init_model=LOSO[k[0]].model)
        add(k, "Transfer + fine-tune", ft.predict(Fte), yte, wk)
        bb = BlackBox(min_child_samples=mc).fit(F[loc], y[loc]); add(k, "Local black box", bb.predict(Fte), yte, wk)
        if wk in (8, 52):
            Fl, yl = F[loc], y[loc]
            add(k, "PVUSA regression", pvusa(Fl, yl)(Fte), yte, wk)
            add(k, "MLP (64-32)", mlp(Fl, yl)(Fte), yte, wk)
        if wk == 8:
            cm = tr & (F.index >= start + pd.Timedelta(weeks=8)) & (F.index < start + pd.Timedelta(weeks=16))
            if cm.sum() >= 100:
                yh_c = ft.predict(F[cm]); r_c = y[cm] - yh_c; yh_t = ft.predict(Fte); r_t = yte - yh_t
                for alpha in (0.1, 0.2):
                    qa = np.quantile(np.abs(r_c), np.ceil((len(r_c) + 1) * (1 - alpha)) / len(r_c))
                    s_c = np.abs(r_c) / (yh_c + 0.05); qn = np.quantile(s_c, min(1, np.ceil((len(r_c) + 1) * (1 - alpha)) / len(r_c)))
                    cov_a = float((np.abs(r_t) <= qa).mean()); cov_n = float((np.abs(r_t) <= qn * (yh_t + 0.05)).mean())
                    conf.append(dict(site=k[0], system=k[1], alpha=alpha, cov_abs=cov_a, width_abs=2 * qa * 100,
                                     cov_norm=cov_n, width_norm=float(np.mean(2 * qn * (yh_t + 0.05)) * 100), n_cal=int(cm.sum())))
                if k[0] == "BR-PVGen":
                    bb8 = bb
                    store[k] = dict(cm=cm, te=te, loc=loc, ft=ft, bb=bb8, k=kk)
    if i % 5 == 0: print(i, k, round(time.time() - t0), "s", flush=True)
if not ONLY_DET:
  acc = pd.DataFrame(rows); acc.to_csv(f"{OUT}/robust_accuracy.csv", index=False)
  pd.DataFrame(conf).to_csv(f"{OUT}/conformal.csv", index=False)
  print(acc.groupby(["site", "method", "weeks"], dropna=False).nRMSE.median().unstack(0).round(2).to_string(), flush=True)
  print(pd.DataFrame(conf).groupby(["site", "alpha"]).median(numeric_only=True).round(3).to_string(), flush=True)

# ---------------------------------------------------------------- 4) real inverter outages in BR-PVGen
H = pd.read_pickle("brpv_work/out/inverter_events_hourly.pkl")
BINS = [(0.01, 0.05), (0.05, 0.10), (0.10, 0.25), (0.25, 1.01)]
ev_rows, al_rows = [], []
def win_feats(F, y, n=3):
    M = pd.concat([y.rename("p"), F[["ghi_k", "temp", "cos_zenith"]]], axis=1)
    Z = pd.concat([M.shift(j).add_suffix(f'_{j}') for j in range(n)], axis=1)
    cont = M.index.to_series().diff(n - 1) == pd.Timedelta(hours=n - 1)
    return Z[cont.values].dropna()
for k, s in store.items():
    if k[1] not in H: continue
    d = SYS[k]; F, y = d["F"], d["y"]; lab = H[k[1]].reindex(F.index)
    cm, te, loc = s["cm"], s["te"] & (F["zenith"] < 80).values, s["loc"]
    pred = {"Hybrid (transfer + 8 wk)": lambda G: s["ft"].predict(G),
            "Physics + scale": lambda G: (s["k"] * G.y_phys).clip(0, 1.2),
            "Black box (8 wk)": lambda G: pd.Series(s["bb"].predict(G), index=G.index)}
    flags = {}
    for nm, f in pred.items():
        tau = float((y[cm] - f(F[cm])).quantile(0.01)); flags[nm] = (y[te] - f(F[te])) < tau
    ok_c = cm & (F.poa_k > 0.2).values; ok_t = te & (F.poa_k > 0.2).values
    pr_c = y[ok_c] / (s["k"] * F.y_phys[ok_c]); pr_t = y[ok_t] / (s["k"] * F.y_phys[ok_t])
    flags["PR threshold"] = (pr_t < pr_c.quantile(0.01)).reindex(y[te].index).fillna(False)
    X = lambda m: pd.concat([y[m].rename("p"), F.loc[m, ["ghi_k", "temp", "cos_zenith"]]], axis=1).dropna()
    iso = IsolationForest(n_estimators=200, random_state=42).fit(X(loc))
    sc_c = -iso.score_samples(X(cm)); Xt = X(te)
    flags["Isolation Forest"] = pd.Series(-iso.score_samples(Xt) > np.quantile(sc_c, 0.99), index=Xt.index).reindex(y[te].index).fillna(False)
    Zl, Zc, Zt = win_feats(F[loc], y[loc]), win_feats(F[cm], y[cm]), win_feats(F[te], y[te])
    ss = StandardScaler().fit(Zl)
    ae = MLPRegressor(hidden_layer_sizes=(16, 4, 16), max_iter=500, early_stopping=True, random_state=42).fit(ss.transform(Zl), ss.transform(Zl))
    err = lambda Z: ((ae.predict(ss.transform(Z)) - ss.transform(Z)) ** 2).mean(axis=1)
    flags["Window autoencoder"] = pd.Series(err(Zt) > np.quantile(err(Zc), 0.99), index=Zt.index).reindex(y[te].index).fillna(False)
    L = lab.loc[y[te].index]; down = L.loss_down.fillna(0); under = L.loss_under.fillna(0)
    evmask = down >= 0.01
    grp = (evmask != evmask.shift()).cumsum()
    idx_ser = pd.Series(range(len(evmask)), index=evmask.index)
    events = [(g.index, float(down[g.index].max())) for _, g in idx_ser[evmask].groupby(grp[evmask])]
    clean = (down == 0) & (under < 0.02)
    for nm, fl in flags.items():
        fl = fl.reindex(y[te].index).fillna(False).astype(bool)
        for ix, sev in events:
            ev_rows.append(dict(system=k[1], detector=nm, severity=sev, hours=len(ix), detected=bool(fl[ix].any())))
        al_rows.append(dict(system=k[1], detector=nm, alarms=int(fl.sum()), explained=int((fl & ((down >= 0.01) | (under >= 0.05))).sum()),
                            FAR=float(fl[clean].mean()), clean_hours=int(clean.sum()), event_hours=int(evmask.sum())))
ev = pd.DataFrame(ev_rows); al = pd.DataFrame(al_rows)
ev.to_csv(f"{OUT}/real_br_events.csv", index=False); al.to_csv(f"{OUT}/real_br_alarms.csv", index=False)
ev["bin"] = pd.cut(ev.severity, [b[0] for b in BINS] + [1.01], right=False)
print(ev.groupby(["detector", "bin"]).detected.agg(["mean", "size"]).unstack().round(3).to_string())
g = al.groupby("detector").agg(alarms=("alarms", "sum"), explained=("explained", "sum"), FAR=("FAR", "median"))
g["explained_frac"] = g.explained / g.alarms; print(g.round(3).to_string(), flush=True)

# ---------------------------------------------------------------- 5) compute cost (one Hong Kong rooftop, full training year)
k = [k for k in SYS if k[0] == "HKUST"][0]; d = SYS[k]; tr = mask(d, d["train"]); te = mask(d, d["test"])
tracemalloc.start(); t1 = time.perf_counter(); m = HybridModel(n_jobs=1).fit(d["F"][tr], d["y"][tr]); fit_s = time.perf_counter() - t1
peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
one = d["F"][te].iloc[:1]; t1 = time.perf_counter()
for _ in range(200): m.predict(one)
pred_ms = (time.perf_counter() - t1) / 200 * 1000
size_kb = len(pickle.dumps(m.model)) / 1e3
import pvlib, pvtwin
w = pd.DataFrame({"ghi": [600.0], "temp": [30.0]}, index=pd.DatetimeIndex([d["F"].index[te][100]]))
from pvtwin import Site, physics_features
site = Site("x", 22.3, 114.3, "Asia/Hong_Kong", 10, "mono-Si", tilt=20, azimuth=180)
t1 = time.perf_counter()
for _ in range(50): physics_features(w.tz_convert("Asia/Hong_Kong"), site)
phys_ms = (time.perf_counter() - t1) / 50 * 1000
cost = dict(cpu=platform.processor() or platform.machine(), train_rows=int(tr.sum()), fit_s=fit_s, fit_peak_MB=peak, model_kB=size_kb,
            predict_one_ms=pred_ms, physics_one_ms=phys_ms)
json.dump(cost, open(f"{OUT}/compute_cost.json", "w"), indent=1); print(cost)
print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/select_robust_v11.py
# ====================================================================================================
FILES['pvtwin/select_robust_v11.py'] = r'''
"""Selects the recalibration rule of the sensor-health layer on the validation period (median over systems of the mean
nRMSE over the validation conditions; Australia with the live reference) and installs the chosen run as robust_v3.csv /
robust_v3_pred.pkl with robust_v3_selected.json. usage: TAG=et11 python3 pvtwin/select_robust_v11.py"""
import os, json, shutil, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); G = "paper_out/generic"; TAG = os.environ.get("TAG", "et11")
d = pd.read_csv(f"{G}/robust_v3_{TAG}.csv")
v = d[(d.stage == "val") & d.model.str.startswith("Twin [") & ~d.model.str.contains("share")]
v = v[~((v.site == "DKASC") & (v.ref == "NASA POWER"))]
g = v.groupby(["site", "model", "system"]).nRMSE.mean().groupby(["site", "model"]).median()
sel = {s: g[s].idxmin().replace("Twin [", "").replace("]", "") for s in ["DKASC", "HKUST"]}
print(g.round(3).to_string()); print("selected:", sel)
json.dump(sel, open(f"{G}/robust_v3_selected.json", "w"))
shutil.copy(f"{G}/robust_v3_{TAG}.csv", f"{G}/robust_v3.csv"); shutil.copy(f"{G}/robust_v3_{TAG}_pred.pkl", f"{G}/robust_v3_pred.pkl")
'''

# ====================================================================================================
# pvtwin/sensorfree_v10.py
# ====================================================================================================
FILES['pvtwin/sensorfree_v10.py'] = r'''
"""sensor-free twin with self-tuning on real data and online-weather error at the PV sites.
(1) For the 38 systems with online weather (5 DKASC, 33 HKUST), the twin driven only by NASA POWER or Open-Meteo:
    physics + first-week scale, and the local hybrid trained on online weather; each static and self-tuned (global 7-day
    factor, started at the beginning of the test period, i.e. no tuning history). Hourly nRMSE/nMAE, daily and monthly nMAE.
(2) Daily GHI error of the online sources against the on-site pyranometer at the PV sites (DKASC 2024-2025; HKUST 2023,
    after the sensor step change), in the same metric as the Pakistan ground-station check (nRMSE % of mean daily GHI)."""
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "paper_out/generic"
def tune(p, yv):
    use = (p > 0.1) & yv.notna()
    num = yv.where(use, 0).rolling(168, min_periods=12).sum().shift(1); den = p.where(use, 0).rolling(168, min_periods=12).sum().shift(1)
    return p * (num / den).clip(0.7, 1.3).fillna(1.0)
def agg(p, y, f, nmin):
    D = pd.DataFrame({"p": p, "y": y}).dropna(); g = D.groupby(D.index.to_period(f)); n = g.size(); S = g.sum()[n >= nmin]
    return float((S.p - S.y).abs().mean() / S.y.mean() * 100)
rows = []
for srcn, lab in [("nasa", "NASA POWER"), ("openmeteo", "Open-Meteo")]:
    C = pd.read_pickle(f"{OUT}/cross3_preds_{srcn}.pkl")
    for key, pr in C["preds"].items():
        y = C["ys"][key]
        for m in ("Physics + 1-wk scale", "Local hybrid"):
            p0 = pr[m].reindex(y.index)
            for tuned in (False, True):
                p = tune(p0, y) if tuned else p0; e = (p - y).dropna()
                rows.append(dict(source=lab, site=key[0], system=key[1], model=m, self_tuning=tuned, nRMSE=float(np.sqrt((e ** 2).mean()) * 100),
                                 nMAE=float(e.abs().mean() * 100), daily_nMAE=agg(p, y, "D", 8), monthly_nMAE=agg(p, y, "M", 150)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/sensorfree_v10.csv", index=False); pd.set_option("display.width", 200)
print(R.groupby(["source", "model", "self_tuning", "site"])[["nRMSE", "nMAE", "daily_nMAE", "monthly_nMAE"]].median().round(2).to_string())
# (2) online GHI vs on-site pyranometer, daily
SYS = pd.read_pickle(f"{OUT}/sys_w_onsite.pkl"); out = []
for site, per in [("DKASC", ("2024-01-01", "2025-12-31")), ("HKUST", ("2023-02-01", "2023-12-31"))]:
    key = [k for k in SYS if k[0] == site][0]; W = SYS[key]["W"]
    g0 = W["ghi"].copy()
    for srcn, lab in [("nasa", "NASA POWER"), ("openmeteo", "Open-Meteo")]:
        o = pd.read_pickle(f"{OUT}/{srcn}_{'dkasc' if site == 'DKASC' else 'hkust'}.pkl")["ghi"].tz_convert(g0.index.tz).reindex(g0.index)
        D = pd.DataFrame({"s": g0, "o": o})[per[0]:per[1]].dropna(); g = D.groupby(D.index.normalize()); n = g.size(); S = g.sum()[n >= 20]
        out.append(dict(site=site, source=lab, days=len(S), daily_nRMSE=float(np.sqrt(((S.o - S.s) ** 2).mean()) / S.s.mean() * 100),
                        bias=float((S.o.sum() / S.s.sum() - 1) * 100)))
print(pd.DataFrame(out).round(2).to_string()); pd.DataFrame(out).to_csv(f"{OUT}/online_vs_onsite_daily.csv", index=False)
'''

# ====================================================================================================
# pvtwin/stats_v10.py
# ====================================================================================================
FILES['pvtwin/stats_v10.py'] = r'''
"""statistics: day-block bootstrap intervals for the headline differences and paired
Wilcoxon tests with Holm correction within each family.
 Block bootstrap: blocks of 7 test days, resampled jointly for all systems of a site (keeps their correlation); statistic =
 median over systems of the difference in hourly nRMSE (A - B); 2000 resamples; 95 % percentile interval.
Families: RQ1 self-tuning (67 systems; predictions); RQ3 twin vs self-tuned raw-sensor ensemble and vs the
online-feature baseline per condition (robust_v3 predictions); deep learning (25 systems)."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(HERE))
G = "paper_out/generic"; rng = np.random.default_rng(42); B = 2000; L = 7
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
def block_ci(pairs):
    """pairs: dict system -> DataFrame(a, b, y) on test hours of one site. Returns median diff, CI lo, hi (nRMSE points, a - b)."""
    keys = list(pairs); S = {}; days = None
    for k in keys:
        d = pairs[k].dropna(); g = pd.DataFrame({"ea": (d.a - d.y) ** 2, "eb": (d.b - d.y) ** 2, "n": 1.0}).groupby(d.index.normalize()).sum(); S[k] = g
        days = g.index if days is None else days.union(g.index)
    days = days.sort_values(); nd = len(days)
    A = {c: np.column_stack([S[k][c].reindex(days).fillna(0).values for k in keys]) for c in ["ea", "eb", "n"]}
    def stat(wd):
        n = wd @ A["n"]; n = np.where(n > 0, n, np.nan); return np.nanmedian(np.sqrt(wd @ A["ea"] / n) * 100 - np.sqrt(wd @ A["eb"] / n) * 100)
    s0 = stat(np.ones(nd)); nb = int(np.ceil(nd / L)); bs = []
    for _ in range(B):
        st = rng.integers(0, nd - L + 1, nb); idx = (st[:, None] + np.arange(L)).ravel()[:nd]; bs.append(stat(np.bincount(idx, minlength=nd).astype(float)))
    lo, hi = np.percentile(bs, [2.5, 97.5]); return s0, lo, hi
boot, tests = [], []
# ---- RQ1: self-tuning (static - self-tuned), predictions
P = pd.read_pickle(f"{G}/estimation_v10_pred.pkl")
for site in ["DKASC", "HKUST", "BR-PVGen"]:
    pairs = {k: pd.DataFrame({"a": D.static, "b": D.main, "y": D.y})[D.test.astype(bool)] for k, D in P.items() if k[0] == site}
    s0, lo, hi = block_ci(pairs); boot.append(dict(family="RQ1 self-tuning", site=site, comparison="static minus self-tuned (hourly nRMSE)", median=s0, lo=lo, hi=hi, n=len(pairs)))
EV = pd.read_csv(f"{G}/estimation_v10.csv"); st = pd.read_csv(f"{G}/estimation_v10_main.csv")
fam = []
for metric in ["nRMSE", "monthly_nMAE"]:
    for site in ["DKASC", "HKUST", "BR-PVGen"]:
        a = st[(st.site == site) & ~st.self_tuning].set_index("system")[metric]; b = st[(st.site == site) & st.self_tuning].set_index("system")[metric].reindex(a.index)
        p = wilcoxon(a, b).pvalue if len(a) >= 6 else np.nan
        fam.append(dict(family="RQ1 self-tuning", comparison=f"self-tuned vs static, {metric}, {site}", n=len(a), better=int((b < a).sum()), p=p))
F = pd.DataFrame(fam); ok = F.p.notna(); F.loc[ok, "p_holm"] = holm(F.p[ok]); tests.append(F)
# ---- RQ1 model choice: stacked vs Extra Trees (validation and test)
fam = []
for col in ["val_nRMSE", "nRMSE"]:
    for site in ["DKASC", "HKUST", "BR-PVGen"]:
        e = EV[(EV.site == site) & EV.self_tuning]
        a = e[e.model == "Hybrid + time (Extra Trees)"].set_index("system")[col]; b = e[e.model == "Stacked ensemble"].set_index("system")[col].reindex(a.index)
        fam.append(dict(family="RQ1 model choice", comparison=f"Extra Trees vs stacked (self-tuned), {col}, {site}", n=len(a), better=int((a < b).sum()), p=wilcoxon(a, b).pvalue if len(a) >= 6 else np.nan))
F = pd.DataFrame(fam); ok = F.p.notna(); F.loc[ok, "p_holm"] = holm(F.p[ok]); tests.append(F)
# ---- RQ3: robust_v3 predictions
SYS = pd.read_pickle(f"{G}/sys_w_onsite.pkl")
R = pd.read_csv(f"{G}/robust_v3.csv"); R = R[R.stage == "test"]; RP = pd.read_pickle(f"{G}/robust_v3_pred.pkl")
import json; SEL = json.load(open(f"{G}/robust_v3_selected.json"))
fam = []
for site, ref in [("DKASC", "NWP (live)"), ("HKUST", "NASA POWER")]:
    tw = f"Twin [{SEL[site]}]"
    for cond in R.cond.unique():
        for other in ["Stacked, raw sensor", "LightGBM + online features"]:
            d = R[(R.site == site) & (R.ref == ref) & (R.cond == cond)]
            a = d[d.model == tw].set_index("system").nRMSE; b = d[d.model == other].set_index("system").nRMSE.reindex(a.index)
            fam.append(dict(family=f"RQ3 {site}", comparison=f"twin vs {other}, {cond}, {site}", n=len(a), better=int((a < b).sum()), p=wilcoxon(a, b).pvalue if len(a) >= 6 else np.nan))
            if cond in ("none", "2 dB", "2 dB AR", "spikes", "stuck", "bias -15%", "dropouts"):
                pairs = {}
                for sysn in a.index:
                    ka, kb = (ref, site, sysn, cond, tw), (ref, site, sysn, cond, other)
                    if ka in RP and kb in RP:
                        y = SYS[(site, sysn)]["y"]; pa = RP[ka]; pairs[sysn] = pd.DataFrame({"a": pa.astype(float), "b": RP[kb].astype(float), "y": y.reindex(pa.index)})
                if pairs:
                    s0, lo, hi = block_ci(pairs); boot.append(dict(family="RQ3", site=site, comparison=f"twin minus {other}, {cond}", median=s0, lo=lo, hi=hi, n=len(pairs)))
F = pd.DataFrame(fam)
for f_, g in F.groupby("family"):
    ok = g.p.notna(); F.loc[g.index[ok], "p_holm"] = holm(g.p[ok])
tests.append(F)
# ---- deep learning (25 systems): static stacked ensemble vs sequence models, clean data, clean training, raw inputs
D = pd.read_csv(f"{G}/dl_v2.csv"); D = D[(D.training == "clean") & (D.inputs == "raw") & (D.noise == "clean")]
piv = D.groupby(["site", "system", "model"]).nRMSE.mean().unstack("model")
MN = pd.read_csv(f"{G}/estimation_v10_main.csv"); stk = MN[~MN.self_tuning].set_index(["site", "system"]).nRMSE
fam = []
for c in piv.columns:
    x = pd.concat([stk.rename("stacked"), piv[c]], axis=1, join="inner").dropna()
    fam.append(dict(family="Deep learning", comparison=f"static Extra Trees vs {c} (clean)", n=len(x), better=int((x.stacked < x[c]).sum()), p=wilcoxon(x.stacked, x[c]).pvalue))
F = pd.DataFrame(fam); F["p_holm"] = holm(F.p); tests.append(F)
T = pd.concat(tests, ignore_index=True); T.to_csv(f"{G}/stats_v10.csv", index=False)
Bt = pd.DataFrame(boot); Bt.to_csv(f"{G}/bootstrap_v10.csv", index=False); pd.set_option("display.width", 220)
print(Bt.round(3).to_string()); print(T.round(4).to_string())
'''

# ====================================================================================================
# pvtwin/tau_select.py
# ====================================================================================================
FILES['pvtwin/tau_select.py'] = r'''
"""Switching rule of the adaptive twin chosen on validation data (main model, 38 systems with online weather).
For each system: models are fitted on the training year without its last 8 weeks and evaluated on those 8 weeks with
injected noise (clean, 20, 10, 5, 2 dB) for hard switching at tau in TAUS and for a soft blend w*clean + (1-w)*robust.
Then models are refitted on the full training year and evaluated on the test period with the same noise levels as robust_main.
The rule per site = the candidate with the lowest mean validation nRMSE over the noise levels (selection in analysis)."""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "robust_main.py")).read().split("rows = []; t0 = time.time()")[0])
TAUS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
def rules(pc, po, w):
    out = {f"tau={t}": np.where(w >= t, pc, po) for t in TAUS}; out["soft"] = w * pc + (1 - w) * po; return out
rows = []; t0 = time.time()
for i, (key, d) in enumerate(SYS.items()):
    if key[0] not in _ONL: continue
    W, sites, y = d["W"], d["sites"], d["y"]
    F0 = addcal(feats(W, sites)); tr = mask(F0, y, d["train"]); te = mask(F0, y, d["test"])
    if tr.sum() < 300 or te.sum() < 300: continue
    if F0.index[tr].dayofyear.nunique() < 330: F0[["ds", "dc"]] = 0.0
    cal = F0[["ds", "dc"]]; day = (F0.zenith < 85).values & W[["ghi", "temp"]].notna().all(axis=1).values
    tend = F0.index[tr].max(); va = tr & (F0.index > tend - pd.Timedelta(days=56)); trf = tr & ~va
    for stage, TR, EV in [("val", trf, va), ("test", tr, te)]:
        src, Wo, ref = pick_online(key[0], W, TR); F = with_online(F0, Wo)
        def FE(Wx): G = feats(Wx, sites).join(cal); return with_online(G, Wo)
        w = stack_fit(F, y, TR); Mc = members(F[TR], y[TR], w)
        rng = np.random.default_rng(1000 + i); Fn = FE(add_noise2(W, day, rng.uniform(2, 20, len(W)), rng))
        Fa = pd.concat([F[TR], Fn[TR]]); ya = pd.concat([y[TR], y[TR]]); okb = Fa[BBO].notna().all(axis=1)
        lo_ = lgbo().fit(Fa[BBO][okb], ya[okb]); mo_ = mlpo().fit(Fa[BBO][okb], ya[okb])
        yev = y[EV].values
        tests = [("clean", "clean", W)] + [("white", s, add_noise2(W, day, s, np.random.default_rng(10 * s + 77 * i + (0 if stage == "test" else 5)))) for s in SNRS] + \
                ([("AR(1) 0.9", 2, add_noise2(W, day, 2, np.random.default_rng(502 + 77 * i), rho=0.9))] if stage == "test" else [])
        for nt, s, Wt in tests:
            Wf, wts = fuse(Wt, Wo, ref); Ff = FE(Wf)[EV]; wg = wts["ghi"].values[EV]
            pc = spred(Mc, Ff); po = np.clip((lo_.predict(Ff[BBO]) + mo_.predict(Ff[BBO].fillna(0))) / 2, 0, 1.2)
            for n, p in rules(pc, po, wg).items():
                rows.append(dict(stage=stage, site=key[0], system=key[1], rule=n, noise=nt, snr=s, nRMSE=nrmse(p, yev), w_med=float(np.nanmedian(wg))))
    print(i, key, round(time.time() - t0), "s", flush=True); pd.DataFrame(rows).to_csv(f"{OUT}/tau_select.csv", index=False)
pd.DataFrame(rows).to_csv(f"{OUT}/tau_select.csv", index=False); print("done", round(time.time() - t0), "s")
'''

# ====================================================================================================
# pvtwin/test_no_lookahead.py
# ====================================================================================================
FILES['pvtwin/test_no_lookahead.py'] = r'''
"""Causality test: every online component of the twin must give the same output at hour t
whether it is run on the full record or on the record truncated at t. Tested on DKASC array A4 (2024-2025, live NWP
reference): self-tuning factor, recalibration with persistence and hysteresis, spike/freeze/gap repair, noise-weighted
fusion and sensor weight, and the adaptive-conformal interval. Run: python pvtwin/test_no_lookahead.py"""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src3 = open(os.path.join(HERE, "robust_v3.py")).read(); exec(src3.split("OUTR = ")[0])
isrc = open(os.path.join(HERE, "intervals_v10.py")).read(); exec(isrc[isrc.index("def run_rel("):isrc.index("def run_cqr(")])
from collections import deque; WIN = 14 * 24
key = ("DKASC", "A4"); d = SYS[key]; W, sites, y = d["W"], d["sites"], d["y"]
nwp = _read_om(NWP_FILES["bm"], W.index.tz).reindex(W.index)
Wo = pd.DataFrame({"ghi": nwp["shortwave_radiation_previous_day1"], "temp": nwp["temperature_2m_previous_day1"], "wind": np.nan}, index=W.index)
F0 = feats(W, sites); tr = mask(F0, y, d["train"]); ref = learn_ref(W, Wo, tr); r0 = ref["ghi"][0]
p = (F0.y_phys * 0.9).where(F0.zenith < 85)
def pipeline(n):
    Wn, Won, Fn, yn, pn = W.iloc[:n], Wo.iloc[:n], F0.iloc[:n], y.iloc[:n], p.iloc[:n]
    st = tune(pn, yn, pd.Series(True, index=pn.index))
    Wf, bad, corr = recal(Wn, Won, r0, Fn, 0.05, 28, 5)
    Wfu, wts = fuse(Wf, Won, ref)
    tnum = np.asarray((pn.index - pn.index[0]) / pd.Timedelta(hours=1)).astype(np.int64)
    lo, hi = run_rel(st.values, yn.values.astype(float), tnum, np.ones(n, bool), 0.8, 0.005)
    return dict(selftune=st.values, ghi_fixed=Wf.ghi.values, corr=corr.values, bad=bad.values.astype(float), fused=Wfu.ghi.values, weight=wts["ghi"].reindex(pn.index).values, lo=lo, hi=hi)
t0 = time.time(); start = int(np.where(tr)[0][-1]) + 24 * 40; full = pipeline(start + 24 * 60)
fails = 0; checked = 0
for t in range(start, start + 24 * 60, 97):
    part = pipeline(t + 1)
    for k, v in part.items():
        a, b = v[-1], full[k][t]; checked += 1
        if not ((np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9): fails += 1; print("LOOKAHEAD", k, t, a, b)
print(f"checked {checked} values at {len(range(start, start + 24 * 60, 97))} cut points: {fails} differences", round(time.time() - t0), "s")
assert fails == 0
'''

# ====================================================================================================
# pvtwin/v2common.py
# ====================================================================================================
FILES['pvtwin/v2common.py'] = r'''
"""Shared pieces for the v2 robustness experiments (exec'd after the top of noise_fair.py).
- Noise v2: GHI noise from the daylight GHI power (as before); temperature noise from the daylight temperature
  VARIANCE, so the SNR does not depend on the unit (deg C vs K). Optional AR(1) correlation (rho) in time.
- Online reference: Open-Meteo or NASA POWER, the one with the smaller relative GHI mismatch on the training period.
- Causal fusion: trailing 7-day variance of the sensor-online mismatch (no future data)."""
ONLINE = {"DKASC": {"Open-Meteo": f"{OUT}/openmeteo_dkasc.pkl", "NASA POWER": f"{OUT}/nasa_dkasc.pkl"},
          "HKUST": {"Open-Meteo": f"{OUT}/openmeteo_hkust.pkl", "NASA POWER": f"{OUT}/nasa_hkust.pkl"}}
_ONL = {s: {n: pd.read_pickle(p) for n, p in v.items()} for s, v in ONLINE.items()}

def ar1(n, rho, rng):
    z = rng.normal(0, 1, n)
    if not rho: return z
    e = np.empty(n); e[0] = z[0]; c = np.sqrt(1 - rho ** 2)
    for t in range(1, n): e[t] = rho * e[t - 1] + c * z[t]
    return e

def add_noise2(W, day, snr, rng, rho=0.0):
    out = W.copy(); snr = np.asarray(snr, dtype=float)
    g = W["ghi"].values.astype(float); sd_g = np.sqrt(np.nanmean(g[day] ** 2) / 10 ** (snr / 10))
    T = W["temp"].values.astype(float); sd_t = np.sqrt(np.nanvar(T[day]) / 10 ** (snr / 10))
    out["ghi"] = np.clip(g + ar1(len(g), rho, rng) * sd_g, 0, None)
    out["temp"] = T + ar1(len(T), rho, rng) * sd_t
    return out

def learn_ref(W, Wo, tr):
    ref = {}
    for c in ["ghi", "temp"]:
        sel = tr & Wo[c].notna().values & W[c].notna().values & ((W[c] > 20).values if c == "ghi" else True)
        if c == "ghi":
            r0 = float(W[c][sel].sum() / Wo[c][sel].sum()); dd = (W[c] - r0 * Wo[c])[sel]; b0 = 0.0
        else:
            r0 = 1.0; b0 = float((W[c] - Wo[c])[sel].mean()); dd = (W[c] - Wo[c] - b0)[sel]
        ref[c] = (r0, b0, float(dd.var()))
    return ref

def pick_online(site, W, tr):
    """Return (name, aligned online frame, ref) of the source with the smallest relative GHI mismatch in training."""
    best = None
    for name, df in _ONL[site].items():
        Wo = df.tz_convert(W.index.tz).reindex(W.index)[["ghi", "temp", "wind"]]
        ref = learn_ref(W, Wo, tr); r0, _, v0 = ref["ghi"]
        sel = tr & W["ghi"].notna().values & (W["ghi"] > 20).values
        rel = v0 / float(np.mean(W["ghi"][sel] ** 2))
        if best is None or rel < best[3]: best = (name, Wo, ref, rel)
    return best[:3]

def fuse(Ws, Wo, ref, win=24 * 7):
    out = Ws.copy(); wts = {}
    for c in ["ghi", "temp"]:
        r0, b0, v0 = ref[c]; s, o = Ws[c], r0 * Wo[c] + b0
        d = s - o; vd = d.rolling(win, min_periods=24).var()          # trailing window: causal
        vs = (vd - v0).clip(lower=0).fillna(0); w = v0 / (v0 + vs); wts[c] = w
        out[c] = (w * s + (1 - w) * o).where(o.notna(), s)
    if "ghi" in out: out["ghi"] = out["ghi"].clip(lower=0)
    return out, wts

def with_online(F, Wo):
    F = F.copy(); F["og"] = (Wo["ghi"] / 1000).values; F["ot"] = Wo["temp"].values; return F

BBO = BB + ["og", "ot"]
LG2 = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=2)

def fit_all2(F, y, k, online=False):
    M = fit_all(F, y, k)
    hy, lg, ml = M["Hybrid (proposed)"], M["LightGBM"], M["MLP"]
    M["Ensemble (hybrid+LightGBM+MLP)"] = lambda G, a=hy, b=lg, c=ml: (np.asarray(a(G)) + np.asarray(b(G)) + np.asarray(c(G))) / 3
    if online:
        ok = F[BBO].notna().all(axis=1)
        m = lgb.LGBMRegressor(**LG2).fit(F[BBO][ok], y[ok]); M["LightGBM + online features"] = lambda G, m=m: m.predict(G[BBO])
        m2 = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)).fit(F[BBO][ok], y[ok])
        M["MLP + online features"] = lambda G, m=m2: m.predict(G[BBO].fillna(0))
    return M

def nrmse(p, yte):
    e = np.clip(np.asarray(p, dtype=float), 0, 1.2) - yte
    return float(np.sqrt(np.nanmean(e ** 2)) * 100)
'''

# ====================================================================================================
# rul_multiyear.py
# ====================================================================================================
FILES['rul_multiyear.py'] = r'''
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlesize": 9, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
M = "paper_out/multiyear"; S = pd.read_pickle(f"{M}/plr_online_samples.pkl")
AGE = {"A2": (2008, "a-Si"), "A3": (2010, "CdTe"), "A4": (2012, "poly-Si"), "A5": (2016, "poly-Si")}
rows, soh = [], {}
for a, (yr, tech) in AGE.items():
    s = np.concatenate([S[(a, "Open-Meteo")], S[(a, "NASA POWER")]]); age = 2025.5 - yr; h = 1 + s * age / 100; soh[a] = h
    rul = np.where(s < 0, np.clip((h - 0.8) / (-s / 100), 0, None), np.inf)
    rows.append(dict(array=a, tech=tech, installed=yr, PLR=np.median(s), PLR_lo=np.percentile(s, 2.5), PLR_hi=np.percentile(s, 97.5), SOH=np.median(h), SOH_lo=np.percentile(h, 5),
                     SOH_hi=np.percentile(h, 95), RUL=np.median(rul), RUL_p10=np.percentile(rul, 10), RUL_p90=np.percentile(rul, 90), P_EOL=(h <= 0.8).mean(), P_loss=(s < 0).mean()))
R = pd.DataFrame(rows); R.to_csv(f"{M}/rul_multiyear.csv", index=False); print(R.round(3).to_string(index=False))
pi = pd.read_pickle(f"{M}/pi_daily.pkl"); dr = pd.read_csv(f"{M}/sensor_vs_online_yearly.csv", index_col=0); P = pd.read_csv(f"{M}/plr_multiyear.csv"); PO = pd.read_csv(f"{M}/plr_multiyear_online.csv")
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6)); ax = ax.ravel()
cl = {"A1": "#7f7f7f", "A2": "#009e73", "A3": "#cc79a7", "A4": "#1f4e79", "A5": "#56b4e9"}
for a in ["A1", "A2", "A3", "A4", "A5"]:
    p = pi[(a, "Hybrid (trained first year)")]; m = p.resample("QS").median()
    ax[0].plot(m.index, m.values, color=cl[a], lw=1.1 if a != "A1" else .9, ls="-" if a != "A1" else "--", label=a)
ax[0].set_ylabel("Performance index"); ax[0].set_title("(a) Quarterly performance index (on-site GHI)"); ax[0].set_ylim(0, 1.25); ax[0].legend(frameon=False, ncol=5, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.06), columnspacing=0.8, handlelength=1.5); ax[0].grid(alpha=.25, lw=.4)
ax[0].annotate("A1: tracker sub-arrays offline", xy=(pd.Timestamp("2017-06-01"), 0.24), xytext=(pd.Timestamp("2016-01-01"), 0.55), fontsize=7, arrowprops=dict(arrowstyle="-", lw=.5))
yrs = [y for y in dr.index if 2015 <= y <= 2025]
SH = pd.read_csv(f"{M}/sensor_history.csv").set_index("timestamp")
series = [("vs NASA POWER", dr.loc[yrs, "sensor/NASA POWER"], "#56b4e9", "o"), ("vs Open-Meteo", dr.loc[yrs, "sensor/Open-Meteo"], "#e69f00", "s"),
          ("vs clear-sky model (clear days)", SH.loc[yrs, "GHI_over_clearsky"], "#555555", "^")]
slopes = {}
for lab, v, col, mk in series:
    v = v / v.iloc[:2].mean(); k = np.polyfit(yrs, v.values, 1); slopes[lab] = 100 * k[0]
    ax[1].plot(yrs, v.values, marker=mk, ms=3, color=col, lw=1, label=f"{lab}: {100*k[0]:+.2f}%/yr"); ax[1].plot(yrs, np.polyval(k, yrs), color=col, ls=":", lw=.9)
print("drift slopes", slopes)
ax[1].set_ylabel("On-site / reference GHI\n(2015–16 = 1)"); ax[1].set_title("(b) Pyranometer drift against three references"); ax[1].legend(frameon=False, fontsize=6.5, loc="lower right"); ax[1].grid(alpha=.25, lw=.4); ax[1].set_ylim(0.92, 1.07)
arr = ["A2", "A3", "A4", "A5"]; x = np.arange(4)
hs = P[P.method == "Hybrid (trained first year)"].set_index("array")
for k, (lab, df_, col) in enumerate([("On-site GHI", hs, "#555555"), ("Open-Meteo", PO[PO.source == "Open-Meteo"].set_index("array").rename(columns={"PLR_yoy": "PLR_yoy"}), "#e69f00"),
                                      ("NASA POWER", PO[PO.source == "NASA POWER"].set_index("array"), "#56b4e9")]):
    v = df_.loc[arr, "PLR_yoy"].values; lo = df_.loc[arr, "lo"].values; hi = df_.loc[arr, "hi"].values
    ax[2].bar(x + (k - 1) * .26, v, .24, color=col, label=lab); ax[2].errorbar(x + (k - 1) * .26, v, yerr=[v - lo, hi - v], fmt="none", ecolor="k", lw=.6, capsize=1.5)
ax[2].axhline(0, color="k", lw=.5); ax[2].set_xticks(x, [f"{a}\n{AGE[a][1]}" for a in arr]); ax[2].set_ylabel("PLR (%/year)"); ax[2].set_title("(c) 2015–2025 YoY PLR, 95% block-bootstrap CI")
ax[2].set_ylim(-1.4, 0.45); ax[2].legend(frameon=False, fontsize=7, loc="upper right", ncol=3); ax[2].grid(axis="y", alpha=.25, lw=.4)
vp = ax[3].violinplot([np.clip(soh[a], 0.6, 1.05) for a in arr], showextrema=False, widths=.8)
for b in vp["bodies"]: b.set_facecolor("#1f4e79"); b.set_alpha(.35)
for i, a in enumerate(arr):
    q = np.percentile(soh[a], [5, 50, 95]); ax[3].plot([i + 1] * 2, [q[0], q[2]], color="k", lw=.8); ax[3].plot(i + 1, q[1], "o", color="k", ms=3)
    r = R.set_index("array").loc[a]; ax[3].text(i + 1, 1.04, (f"RUL {r.RUL:.0f} y" if r.P_loss >= 0.95 else "loss n.s."), ha="center", fontsize=7)
ax[3].axhline(0.8, color="#d55e00", ls="--", lw=.8); ax[3].text(4.45, 0.805, "80% EOL", fontsize=7, color="#d55e00", ha="right", va="bottom")
ax[3].set_xticks(range(1, 5), arr); ax[3].set_ylabel("SOH, mid-2025"); ax[3].set_ylim(0.6, 1.08); ax[3].set_title("(d) SOH from sensor-free PLR"); ax[3].grid(axis="y", alpha=.25, lw=.4)
fig.tight_layout(); fig.savefig("journal/figures/fig_longterm.pdf"); plt.close(fig); print("fig ok")
'''

# ====================================================================================================
# sitecustomize.py
# ====================================================================================================
FILES['sitecustomize.py'] = r'''
"""Loaded by every step (PYTHONPATH): if a pandas installation reads numeric CSV columns as pyarrow-backed types, they are
converted to plain float64/int64 so that the scripts behave the same as on the machine that produced the paper."""
try:
    import pandas as _pd
    _read_csv = _pd.read_csv
    def _numpy_numeric(d):
        if isinstance(d, _pd.DataFrame):
            for c in d.columns:
                t = d[c].dtype
                if "pyarrow" in str(t) and _pd.api.types.is_numeric_dtype(t):
                    d[c] = d[c].astype("float64" if "double" in str(t) or "float" in str(t) else "Int64").astype("float64" if "double" in str(t) or "float" in str(t) else "int64", errors="ignore")
        return d
    def read_csv(*a, **k):
        return _numpy_numeric(_read_csv(*a, **k))
    _pd.read_csv = read_csv
except Exception:
    pass
'''


if __name__ == "__main__" or "get_ipython" in globals():
    main()
