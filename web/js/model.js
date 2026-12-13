/*
 * In-browser inference for the NBA playoff model.
 *
 * Mirrors the scikit-learn pipeline exported by src/export_web.py:
 *   raw features -> median impute -> standardise
 *     -> XGBoost trees  -> P(xgb)  ┐
 *     -> LightGBM trees -> P(lgbm) ┴-> logistic meta-learner -> P(home win)
 *
 * Also computes exact TreeSHAP values for the XGBoost base model (the same
 * numbers shap.TreeExplainer gives in Python). Pure functions, no DOM: this
 * file is loaded by the page and by the Node parity tests.
 */
(function (root) {
  "use strict";

  const LEAF = -1;
  const f32 = Math.fround;
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  /* Same formulas as src/config.py FEATURE_FORMULAS, looked up by name so the
     order always follows model.features. */
  const STATS = ["SRS", "ORTG", "DRTG", "TS", "TOV", "OREB", "WPCT"];
  const FORMULAS = {
    SRS_DIFF: (h, a) => h.SRS - a.SRS,
    ORTG_DIFF: (h, a) => h.ORTG - a.DRTG,
    DRTG_DIFF: (h, a) => a.ORTG - h.DRTG,
    NET_RTG_DIFF: (h, a) => (h.ORTG - h.DRTG) - (a.ORTG - a.DRTG),
    TS_DIFF: (h, a) => h.TS - a.TS,
    TOV_DIFF: (h, a) => a.TOV - h.TOV,
    OREB_DIFF: (h, a) => h.OREB - a.OREB,
    WPCT_DIFF: (h, a) => h.WPCT - a.WPCT,
  };
  for (const k of STATS) {
    FORMULAS["HOME_" + k] = (h) => h[k];
    FORMULAS["AWAY_" + k] = (h, a) => a[k];
  }

  function buildFeatureVector(h, a, names) {
    return names.map((n) => {
      if (!FORMULAS[n]) throw new Error("Unknown feature " + n);
      return FORMULAS[n](h, a);
    });
  }

  function preprocess(model, raw) {
    return raw.map((v, i) => {
      const x = Number.isFinite(v) ? v : model.impute[i];
      return (x - model.mean[i]) / model.scale[i];
    });
  }

  /* XGBoost: compares in float32, x < threshold goes "yes" (left). */
  function xgbNext(t, i, z) {
    const v = z[t.f[i]];
    if (Number.isNaN(v)) return t.m[i];
    return f32(v) < f32(t.t[i]) ? t.l[i] : t.r[i];
  }

  function xgbMargin(model, z) {
    let sum = model.xgb.base_margin;
    for (const t of model.xgb.trees) {
      let i = 0;
      while (t.f[i] !== LEAF) i = xgbNext(t, i, z);
      sum += t.v[i];
    }
    return sum;
  }

  /* LightGBM: x <= threshold goes left; missing values follow default_left. */
  function lgbmRaw(model, z) {
    let sum = 0;
    for (const t of model.lgbm.trees) {
      let i = 0;
      while (t.f[i] !== LEAF) {
        let v = z[t.f[i]];
        const mt = t.mt[i];
        if (Number.isNaN(v) && mt !== 2) v = 0;
        const missing = (mt === 1 && Math.abs(v) <= 1e-35) || (mt === 2 && Number.isNaN(v));
        if (missing) i = t.dl[i] ? t.l[i] : t.r[i];
        else i = v <= t.t[i] ? t.l[i] : t.r[i];
      }
      sum += t.v[i];
    }
    return sum;
  }

  function predictRaw(model, raw) {
    const z = preprocess(model, raw);
    const pX = sigmoid(xgbMargin(model, z));
    const pL = sigmoid(lgbmRaw(model, z));
    const w = model.meta.coef;
    return {
      prob: sigmoid(model.meta.intercept + w[0] * pX + w[1] * pL),
      pXgb: pX,
      pLgbm: pL,
      scaled: z,
    };
  }

  function predict(model, homeStats, awayStats) {
    const raw = buildFeatureVector(homeStats, awayStats, model.features);
    return Object.assign(predictRaw(model, raw), { raw });
  }

  /* ── TreeSHAP (Lundberg et al. 2018, Algorithm 2), path-dependent ─────── */

  function extend(m, pz, po, pi) {
    const l = m.length;
    const out = m.map((e) => ({ d: e.d, z: e.z, o: e.o, w: e.w }));
    out.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 });
    for (let i = l - 1; i >= 0; i--) {
      out[i + 1].w += (po * out[i].w * (i + 1)) / (l + 1);
      out[i].w = (pz * out[i].w * (l - i)) / (l + 1);
    }
    return out;
  }

  function unwind(m, idx) {
    const l = m.length - 1;
    const out = m.map((e) => ({ d: e.d, z: e.z, o: e.o, w: e.w }));
    const { z: zi, o: oi } = out[idx];
    let n = out[l].w;
    for (let j = l - 1; j >= 0; j--) {
      if (oi !== 0) {
        const t = out[j].w;
        out[j].w = (n * (l + 1)) / ((j + 1) * oi);
        n = t - (out[j].w * zi * (l - j)) / (l + 1);
      } else {
        out[j].w = (out[j].w * (l + 1)) / (zi * (l - j));
      }
    }
    for (let j = idx; j < l; j++) {
      out[j].d = out[j + 1].d;
      out[j].z = out[j + 1].z;
      out[j].o = out[j + 1].o;
    }
    out.pop();
    return out;
  }

  function treeShap(t, z, phi) {
    (function recurse(j, m, pz, po, pi) {
      m = extend(m, pz, po, pi);
      if (t.f[j] === LEAF) {
        for (let i = 1; i < m.length; i++) {
          const w = unwind(m, i).reduce((s, e) => s + e.w, 0);
          phi[m[i].d] += w * (m[i].o - m[i].z) * t.v[j];
        }
        return;
      }
      const d = t.f[j];
      const hot = xgbNext(t, j, z);
      const cold = hot === t.l[j] ? t.r[j] : t.l[j];
      let iz = 1, io = 1;
      const k = m.findIndex((e, idx) => idx > 0 && e.d === d);
      if (k !== -1) {
        iz = m[k].z;
        io = m[k].o;
        m = unwind(m, k);
      }
      recurse(hot, m, (iz * t.c[hot]) / t.c[j], io, d);
      recurse(cold, m, (iz * t.c[cold]) / t.c[j], 0, d);
    })(0, [], 1, 1, -1);
  }

  /* SHAP values of the XGBoost base model, in log-odds (positive favours home). */
  function shapValues(model, raw) {
    const z = preprocess(model, raw);
    const phi = new Array(z.length).fill(0);
    for (const t of model.xgb.trees) treeShap(t, z, phi);
    return phi;
  }

  /* ── Best-of-7 series (2-2-1-1-1; team A has home court) ───────────────── */
  const SERIES_HOSTS = ["A", "A", "B", "B", "A", "B", "A"];

  /* Exact outcome distribution, treating games as independent.
     a[k] / b[k] = P(A / B wins the series in 4 + k games). */
  function seriesOutcomes(pAHome, pAAway, winsNeeded = 4) {
    let states = new Map([["0,0", 1]]);
    const a = new Array(winsNeeded).fill(0);
    const b = new Array(winsNeeded).fill(0);
    SERIES_HOSTS.forEach((host, game) => {
      const p = host === "A" ? pAHome : pAAway;
      const next = new Map();
      for (const [key, q] of states) {
        const [wa, wb] = key.split(",").map(Number);
        for (const [won, prob] of [[true, p], [false, 1 - p]]) {
          const na = wa + (won ? 1 : 0), nb = wb + (won ? 0 : 1);
          if (na === winsNeeded) a[game + 1 - winsNeeded] += q * prob;
          else if (nb === winsNeeded) b[game + 1 - winsNeeded] += q * prob;
          else next.set(na + "," + nb, (next.get(na + "," + nb) || 0) + q * prob);
        }
      }
      states = next;
    });
    return { aWins: a.reduce((x, y) => x + y, 0), a, b };
  }

  function predictSeries(model, statsA, statsB) {
    const pAHome = predict(model, statsA, statsB).prob;
    const pBHome = predict(model, statsB, statsA).prob;
    return Object.assign(seriesOutcomes(pAHome, 1 - pBHome), { pAHome, pAAway: 1 - pBHome });
  }

  const api = { buildFeatureVector, preprocess, predictRaw, predict, shapValues, sigmoid,
                seriesOutcomes, predictSeries, FORMULAS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.NBAModel = api;
})(typeof window !== "undefined" ? window : globalThis);
