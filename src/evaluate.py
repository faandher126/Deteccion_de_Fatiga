"""
Evaluación completa del sistema: curvas de detección, ROC/PR, curva de
operación (falsos positivos por hora vs. episodios detectados), análisis de
falsos positivos por causa y por fuente, y beneficio de la personalización.

  python evaluate.py --synthetic                                   # demo con datos sintéticos
  python evaluate.py --calib "logs/calib_*.csv" --test "logs/ruta_*.csv"   # datos reales etiquetados

Los CSV deben tener: driver_id, session_id, t, ear, mar, pitch, yaw, face, label
(y opcionalmente confounder). Es el formato que escribe run_detector.py.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, classification_report, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve, average_precision_score)

from config import CFG, LABEL_NAMES
from features import (FEATURES, RuleEngine, default_thresholds, frames_to_windows, rule_score,
                      thresholds_from_calibration)
from models import DriverProfile, SupervisedModel, fuse

# Paleta categórica validada (orden fijo) + tintas de texto
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2,
    "figure.dpi": 130, "savefig.bbox": "tight",
})

METHODS = ["Reglas umbral fijo", "Reglas personalizadas", "Isolation Forest",
           "Autoencoder", "Supervisado (RF)", "Fusión IA"]
EARLY_S = 45.0          # un episodio cuenta como 'detección temprana' si se alerta en <= 45 s
TOL_S = CFG.win_s       # tolerancia = largo de ventana: una alerta hasta 30 s después de un episodio
                        # aún 've' ese episodio en su ventana, no se cuenta como FP


# --------------------------------------------------------------------------- utilidades
def rule_events(frames, th):
    eng = RuleEngine(th, CFG)
    out = []
    for r in frames[["t", "ear", "mar", "pitch", "yaw", "face"]].itertuples(index=False):
        for ev in eng.update(r.t, r._asdict()):
            out.append((r.t, ev))
    return out


def window_alerts(t, risk, thr, consecutive=CFG.risk_consecutive, cooldown=CFG.alert_cooldown_s):
    alerts, cnt, last = [], 0, -1e9
    for ti, r in zip(t, risk):
        cnt = cnt + 1 if r >= thr else 0
        if cnt >= consecutive and ti - last >= cooldown:
            alerts.append(ti); last = ti
    return alerts


def episodes(frames):
    lab = frames["label"].to_numpy()
    t = frames["t"].to_numpy()
    out, start = [], None
    for i in range(len(lab)):
        if lab[i] != 0 and (start is None or lab[i] != lab[start]):
            if start is not None:
                out.append((t[start], t[i - 1], int(lab[start])))
            start = i
        elif lab[i] == 0 and start is not None:
            out.append((t[start], t[i - 1], int(lab[start]))); start = None
    if start is not None:
        out.append((t[start], t[-1], int(lab[start])))
    return out


def score_alerts(frames, alert_times, sources=None):
    """Clasifica cada alerta como TP / FP y mide episodios detectados y latencia."""
    t = frames["t"].to_numpy()
    lab = frames["label"].to_numpy()
    conf = frames["confounder"].to_numpy() if "confounder" in frames else np.array(["?"] * len(t))
    eps = episodes(frames)
    fps, tp = [], 0
    for k, at in enumerate(alert_times):
        sel = (t >= at - TOL_S) & (t <= at)
        if (lab[sel] != 0).any():
            tp += 1
        else:
            i = min(np.searchsorted(t, at), len(t) - 1)
            fps.append({"t": at, "confounder": conf[i], "source": sources[k] if sources else "modelo"})
    det, early, lat = 0, 0, []
    for a, b, _ in eps:
        hits = [x for x in alert_times if a <= x <= b + TOL_S]
        if hits:
            det += 1; lat.append(hits[0] - a)
            early += int(hits[0] - a <= EARLY_S)
    normal_h = (lab == 0).sum() / max(len(t) / (t[-1] - t[0]), 1) / 3600
    return {"tp": tp, "fp": len(fps), "fp_list": fps, "episodes": len(eps), "detected": det, "early": early,
            "latencies": lat, "normal_h": normal_h}


# --------------------------------------------------------------------------- pipeline
def run(calib, test, outdir, seed=0):
    os.makedirs(outdir, exist_ok=True)
    W, per_drv = [], {}
    for drv in sorted(test["driver_id"].unique()):
        cf = calib[calib.driver_id == drv].sort_values("t")
        tf = test[test.driver_id == drv].sort_values("t").reset_index(drop=True)
        th_p, th_g = thresholds_from_calibration(cf, CFG), default_thresholds(CFG)
        prof = DriverProfile(drv, th_p, CFG).fit(frames_to_windows(cf, th_p, CFG), seed=seed)
        wp = frames_to_windows(tf, th_p, CFG)
        wg = frames_to_windows(tf, th_g, CFG)
        wp["driver_id"] = drv
        wp["rule_g"], wp["rule_p"] = rule_score(wg, CFG), rule_score(wp, CFG)
        wp["if_n"], wp["ae_n"] = prof.scores(wp)
        W.append(wp)
        per_drv[drv] = {"frames": tf, "th_p": th_p, "th_g": th_g,
                        "ev_p": rule_events(tf, th_p), "ev_g": rule_events(tf, th_g)}
        print(f"  {drv}: EAR abierto={th_p['ear_open']:.3f}  umbral EAR={th_p['ear_thr']:.3f}  "
              f"umbral MAR={th_p['mar_thr']:.2f}")
    W = pd.concat(W, ignore_index=True)

    # ---- supervisado con validación deja-un-conductor-fuera ----
    P = np.zeros((len(W), 3))
    imp = []
    for drv in W.driver_id.unique():
        tr, te = W.driver_id != drv, W.driver_id == drv
        m = SupervisedModel(seed).fit(W[tr])
        P[te.to_numpy()] = m.predict_proba(W[te])
        imp.append(m.feature_importance())
    W[["p_norm", "p_drowsy", "p_distr"]] = P
    W["risk"], W["kind"] = fuse(P, W["if_n"].to_numpy(), W["ae_n"].to_numpy(), CFG)
    final = SupervisedModel(seed).fit(W)
    os.makedirs("models", exist_ok=True)
    final.save(os.path.join("models", "supervised.joblib"))   # modelo listo para run_detector.py

    scores = {
        "Reglas umbral fijo": np.clip(W.rule_g / 2, 0, 1), "Reglas personalizadas": np.clip(W.rule_p / 2, 0, 1),
        "Isolation Forest": W.if_n, "Autoencoder": W.ae_n, "Supervisado (RF)": 1 - W.p_norm, "Fusión IA": W.risk,
    }
    y = (W.label != 0).astype(int).to_numpy()
    metrics = {"ventanas": int(len(W)), "conductores": int(W.driver_id.nunique()), "auc_roc": {}, "auc_pr": {}}

    # ---- 1) ROC y PR ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, mth in enumerate(METHODS):
        s = np.asarray(scores[mth])
        fpr, tpr, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
        a_roc, a_pr = roc_auc_score(y, s), average_precision_score(y, s)
        metrics["auc_roc"][mth], metrics["auc_pr"][mth] = round(a_roc, 3), round(a_pr, 3)
        ax[0].plot(fpr, tpr, color=C[i], label=f"{mth} ({a_roc:.2f})")
        ax[1].plot(rc, pr, color=C[i], label=f"{mth} ({a_pr:.2f})")
    ax[0].plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    ax[0].set(title="Curva ROC (ventanas, riesgo vs normal)", xlabel="Tasa de falsos positivos",
              ylabel="Tasa de verdaderos positivos")
    ax[1].set(title="Precisión–Recall", xlabel="Recall (sensibilidad)", ylabel="Precisión")
    ax[0].legend(title="Método (AUC)", fontsize=8, title_fontsize=8, loc="lower right")
    ax[1].legend(title="Método (AP)", fontsize=8, title_fontsize=8, loc="lower left")
    fig.savefig(os.path.join(outdir, "02_roc_pr.png")); plt.close(fig)

    # ---- 2) curva de operación: FP/hora vs episodios detectados ----
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    op = {}
    for i, mth in enumerate(METHODS):
        pts = []
        for thr in np.linspace(0.2, 0.95, 31):
            tot = {"fp": 0, "det": 0, "eps": 0, "h": 0.0}
            for drv, g in W.groupby("driver_id"):
                s = np.asarray(scores[mth])[g.index]
                r = score_alerts(per_drv[drv]["frames"], window_alerts(g.t_end.to_numpy(), s, thr))
                tot["fp"] += r["fp"]; tot["det"] += r["early"]; tot["eps"] += r["episodes"]; tot["h"] += r["normal_h"]
            pts.append((thr, tot["fp"] / tot["h"], tot["det"] / tot["eps"]))
        pts = np.array(pts); op[mth] = pts
        if mth == "Fusión IA":
            print("  Fusión IA  umbral | FP/h | detección<=45s\n" + "\n".join(f"   {a:.3f} | {b:6.2f} | {c:.1%}" for a, b, c in pts))
        ax.plot(pts[:, 1], pts[:, 2] * 100, color=C[i], marker="o", ms=3, label=mth)
    ax.set(title="Curva de operación del sistema de alertas", xlabel="Falsos positivos por hora de conducción normal (escala log)",
           ylabel=f"Episodios detectados en ≤ {EARLY_S:.0f} s (%)")
    ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, 600); ax.set_ylim(0, 102)
    ax.set_xticks([0, 1, 2, 5, 10, 20, 50, 100, 200, 500], ["0", "1", "2", "5", "10", "20", "50", "100", "200", "500"])
    ax.axvline(5, color="#bbbbbb", lw=1, ls=":")
    ax.text(5.3, 3, "meta: < 5 FP/h", color=INK2, fontsize=8)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(outdir, "03_curva_operacion_fp_hora.png")); plt.close(fig)

    # ---- 3) sistemas completos (reglas por frame + ventanas) en el punto de operación ----
    systems = {"Umbral fijo (sin IA)": {}, "IA personalizada": {}}
    for drv, g in W.groupby("driver_id"):
        d = per_drv[drv]
        ev_g = [(t, s) for t, s in d["ev_g"]]
        wa = window_alerts(g.t_end.to_numpy(), g.risk.to_numpy(), CFG.risk_thr)
        ev_p = [(t, s) for t, s in d["ev_p"]] + [(t, "modelo_IA") for t in wa]
        for name, ev in (("Umbral fijo (sin IA)", ev_g), ("IA personalizada", ev_p)):
            ev = sorted(ev)
            systems[name][drv] = score_alerts(d["frames"], [e[0] for e in ev], [e[1] for e in ev])

    summary = {}
    for name, res in systems.items():
        fp = sum(r["fp"] for r in res.values()); h = sum(r["normal_h"] for r in res.values())
        det = sum(r["detected"] for r in res.values()); eps = sum(r["episodes"] for r in res.values())
        tp = sum(r["tp"] for r in res.values())
        early = sum(r["early"] for r in res.values())
        lat = [x for r in res.values() for x in r["latencies"]]
        summary[name] = {"fp_total": fp, "fp_por_hora": round(fp / h, 2), "alertas_correctas": tp,
                         "precision_alertas": round(tp / max(tp + fp, 1), 3),
                         "episodios_detectados": f"{det}/{eps}", "recall_episodios": round(det / eps, 3),
                         "deteccion_temprana_45s": round(early / eps, 3),
                         "latencia_mediana_s": round(float(np.median(lat)), 1) if lat else None}
    metrics["sistemas"] = summary

    # ---- 4) análisis de falsos positivos: por causa y por fuente ----
    def fp_table(name, key):
        rows = [f[key] for r in systems[name].values() for f in r["fp_list"]]
        return pd.Series(rows, dtype=object).value_counts()
    hours = {n: sum(r["normal_h"] for r in res.values()) for n, res in systems.items()}
    conf_order = ["ninguno", "espejos", "hablar_reir", "iluminacion", "lentes"]
    fs_est = 1.0 / np.median(np.diff(test.t.to_numpy()[:2000]))
    conf_hours = test[test.label == 0].groupby("confounder").size() / fs_est / 3600
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    xs = np.arange(len(conf_order)); bw = 0.38
    fp_by_cause = {}
    for j, name in enumerate(systems):
        cnt = fp_table(name, "confounder").reindex(conf_order, fill_value=0)
        rate = cnt / conf_hours.reindex(conf_order).fillna(np.inf).to_numpy()
        fp_by_cause[name] = rate.round(2).to_dict()
        bars = ax[0].bar(xs + (j - 0.5) * (bw + 0.02), rate.to_numpy(), bw, color=C[1 - j], label=name)
        ax[0].bar_label(bars, fmt="%.1f", fontsize=7, color=INK2, padding=2)
    ax[0].set_xticks(xs, ["sin factor", "espejos", "hablar/reír", "iluminación", "lentes"])
    ax[0].set(title="Falsos positivos por causa", ylabel="FP por hora en esa condición")
    ax[0].legend(fontsize=8)
    src_order = ["microsueno", "bostezo", "cabeza_caida", "distraccion", "rostro_perdido", "modelo_IA"]
    xs2 = np.arange(len(src_order))
    fp_by_src = {}
    for j, name in enumerate(systems):
        cnt = fp_table(name, "source").reindex(src_order, fill_value=0)
        fp_by_src[name] = cnt.astype(int).to_dict()
        bars = ax[1].bar(xs2 + (j - 0.5) * (bw + 0.02), cnt.to_numpy() / hours[name], bw, color=C[1 - j], label=name)
        ax[1].bar_label(bars, fmt="%.1f", fontsize=7, color=INK2, padding=2)
    ax[1].set_xticks(xs2, ["microsueño", "bostezo", "cabeza caída", "distracción", "rostro perdido", "modelo IA"],
                     rotation=15)
    ax[1].set(title="Falsos positivos por regla / fuente que disparó", ylabel="FP por hora normal")
    fig.savefig(os.path.join(outdir, "04_falsos_positivos_causa_fuente.png")); plt.close(fig)
    metrics["fp_por_hora_por_causa"] = fp_by_cause
    metrics["fp_por_fuente"] = fp_by_src

    # ---- 5) personalización: FP/h por conductor vs su apertura natural de ojos ----
    drvs = sorted(per_drv, key=lambda d: per_drv[d]["th_p"]["ear_open"])
    fig, ax = plt.subplots(figsize=(10, 4))
    xs3 = np.arange(len(drvs))
    for j, name in enumerate(systems):
        v = [systems[name][d]["fp"] / systems[name][d]["normal_h"] for d in drvs]
        ax.bar(xs3 + (j - 0.5) * (bw + 0.02), v, bw, color=C[1 - j], label=name)
    ax.set_xticks(xs3, [f"{d}\nEAR {per_drv[d]['th_p']['ear_open']:.2f}" for d in drvs], fontsize=8)
    ax.set(title="Falsos positivos por conductor (ordenados por apertura natural de ojos)", ylabel="FP por hora normal")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(outdir, "05_personalizacion_por_conductor.png")); plt.close(fig)

    # ---- 6) matriz de confusión (supervisado) ----
    yp = P.argmax(1)
    cm = confusion_matrix(W.label, yp, labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    names = [LABEL_NAMES[i] for i in range(3)]
    ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else INK)
    ax.set(title="Matriz de confusión (deja-un-conductor-fuera)", xlabel="Predicho", ylabel="Real")
    fig.savefig(os.path.join(outdir, "06_matriz_confusion.png")); plt.close(fig)
    metrics["reporte_supervisado"] = classification_report(W.label, yp, labels=[0, 1, 2], target_names=names,
                                                           output_dict=True, zero_division=0)

    # ---- 7) importancia de características ----
    im = pd.concat(imp, axis=1).mean(axis=1).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.barh(im.index, im.values, color=C[0], height=0.6); ax.grid(axis="y", visible=False)
    ax.set(title="Importancia de características (Random Forest)", xlabel="Importancia media")
    fig.savefig(os.path.join(outdir, "07_importancia_caracteristicas.png")); plt.close(fig)

    # ---- 8) curvas de detección en el tiempo (2 conductores) ----
    for drv in [drvs[0], drvs[-1]]:
        plot_timeline(drv, per_drv[drv], W[W.driver_id == drv], outdir)

    W.to_csv(os.path.join(outdir, "ventanas_con_puntajes.csv"), index=False)
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
    write_report(metrics, outdir)
    return metrics


def plot_timeline(drv, d, w, outdir):
    f = d["frames"]; th = d["th_p"]; t = f.t / 60
    fig, ax = plt.subplots(5, 1, figsize=(13, 10), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.35]})
    shade = {1: (C[3], "somnolencia (real)"), 2: (C[2], "distracción (real)")}
    for a, b, k in episodes(f):
        for axi in ax[:4]:
            axi.axvspan(a / 60, b / 60, color=shade[k][0], alpha=0.15, lw=0)
    ax[0].plot(t, f.ear, color=C[0], lw=0.6)
    ax[0].axhline(th["ear_thr"], color=C[7], lw=1.2, ls="--")
    ax[0].axhline(d["th_g"]["ear_thr"], color=INK2, lw=1, ls=":")
    ax[0].text(t.iloc[-1], th["ear_thr"], " umbral\n personal", color=INK2, fontsize=7, va="center")
    ax[0].text(t.iloc[-1], d["th_g"]["ear_thr"], " umbral fijo", color=INK2, fontsize=7, va="top")
    ax[0].set(ylabel="EAR (ojos)", title=f"Curvas de detección – {drv}")
    ax[1].plot(t, f.mar, color=C[1], lw=0.6); ax[1].axhline(th["mar_thr"], color=C[7], lw=1.2, ls="--")
    ax[1].set(ylabel="MAR (boca)")
    ax[2].plot(t, f.pitch - th["pitch_base"], color=C[6], lw=0.6, label="pitch (cabeza arriba/abajo)")
    ax[2].plot(t, f.yaw - th["yaw_base"], color=C[2], lw=0.6, label="yaw (giro lateral)")
    ax[2].axhline(-CFG.head_drop_deg, color=C[7], lw=1.2, ls="--")
    ax[2].set(ylabel="Δ ángulo (°)")
    for ln in ax[2].legend(fontsize=7, loc="upper left", ncol=2).get_lines():
        ln.set_linewidth(2)
    tw = w.t_end / 60
    ax[3].plot(tw, w.risk, color=C[0], label="Fusión IA")
    ax[3].plot(tw, w.if_n, color=C[2], lw=1, alpha=0.8, label="Isolation Forest")
    ax[3].plot(tw, w.ae_n, color=C[4], lw=1, alpha=0.8, label="Autoencoder")
    ax[3].axhline(CFG.risk_thr, color=C[7], lw=1.2, ls="--")
    ax[3].set(ylabel="Riesgo [0–1]", ylim=(0, 1.02)); ax[3].legend(fontsize=7, loc="upper left", ncol=3)
    # marcas de alertas
    wa = window_alerts(w.t_end.to_numpy(), w.risk.to_numpy(), CFG.risk_thr)
    evs = d["ev_p"]
    ax[4].scatter([e[0] / 60 for e in evs], [1] * len(evs), marker="|", s=200, color=C[1], label="reglas instantáneas")
    ax[4].scatter([x / 60 for x in wa], [0] * len(wa), marker="|", s=200, color=C[0], label="modelo IA")
    ax[4].set(yticks=[0, 1], yticklabels=["IA", "reglas"], ylim=(-0.6, 1.6), xlabel="Tiempo (min)")
    ax[4].grid(False); ax[4].set_title("Alertas emitidas", fontsize=9, loc="left")
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=C[3], alpha=0.3, label="somnolencia (real)"),
                          Patch(color=C[2], alpha=0.3, label="distracción (real)")],
                 fontsize=7, loc="lower left", ncol=2)
    fig.savefig(os.path.join(outdir, f"01_curvas_deteccion_{drv}.png")); plt.close(fig)


def write_report(m, outdir):
    L = ["# Resultados de evaluación\n",
         f"Ventanas evaluadas: {m['ventanas']} · Conductores: {m['conductores']}\n",
         "## Detección por ventana (riesgo vs normal)\n", "| Método | AUC-ROC | AUC-PR |", "|---|---|---|"]
    for k in METHODS:
        L.append(f"| {k} | {m['auc_roc'][k]:.3f} | {m['auc_pr'][k]:.3f} |")
    L += ["\n## Sistema completo de alertas\n",
          "| Sistema | FP/hora | Precisión de alertas | Episodios detectados | Detectados en ≤45 s | Latencia mediana (s) |",
          "|---|---|---|---|---|---|"]
    for k, v in m["sistemas"].items():
        L.append(f"| {k} | {v['fp_por_hora']} | {v['precision_alertas']:.1%} | {v['episodios_detectados']} "
                 f"({v['recall_episodios']:.0%}) | {v['deteccion_temprana_45s']:.0%} | {v['latencia_mediana_s']} |")
    L += ["\n## Falsos positivos por causa (FP/hora en esa condición)\n",
          "| Causa | " + " | ".join(m["fp_por_hora_por_causa"]) + " |", "|---|---|---|"]
    causes = list(next(iter(m["fp_por_hora_por_causa"].values())).keys())
    for c in causes:
        L.append(f"| {c} | " + " | ".join(str(v[c]) for v in m["fp_por_hora_por_causa"].values()) + " |")
    L += ["\n## Falsos positivos por fuente (conteo)\n",
          "| Fuente | " + " | ".join(m["fp_por_fuente"]) + " |", "|---|---|---|"]
    for s in next(iter(m["fp_por_fuente"].values())):
        L.append(f"| {s} | " + " | ".join(str(v[s]) for v in m["fp_por_fuente"].values()) + " |")
    r = m["reporte_supervisado"]
    L += ["\n## Clasificador supervisado (deja-un-conductor-fuera)\n", "| Clase | Precisión | Recall | F1 |", "|---|---|---|---|"]
    for c in ["normal", "somnolencia", "distraccion"]:
        L.append(f"| {c} | {r[c]['precision']:.2f} | {r[c]['recall']:.2f} | {r[c]['f1-score']:.2f} |")
    open(os.path.join(outdir, "reporte_resultados.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--calib"); ap.add_argument("--test")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--drivers", type=int, default=10)
    a = ap.parse_args()
    if a.synthetic:
        from synthetic_data import generate
        calib, test = generate(a.drivers)
    else:
        calib = pd.concat([pd.read_csv(f) for f in glob.glob(a.calib)], ignore_index=True)
        test = pd.concat([pd.read_csv(f) for f in glob.glob(a.test)], ignore_index=True)
        if "confounder" not in test:
            test["confounder"] = "ninguno"
    print("Evaluando...")
    m = run(calib, test, a.out)
    print(json.dumps(m["sistemas"], indent=2, ensure_ascii=False))
    print("AUC-ROC:", m["auc_roc"])
