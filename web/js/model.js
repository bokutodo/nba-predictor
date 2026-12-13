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

  /* Same order and formulas as features.py / predict.build_feature_vector. */
  function buildFeatureVector(h, a) {
    const netH = h.ORTG - h.DRTG;
    const netA = a.ORTG - a.DRTG;
    return [
      h.SRS - a.SRS,      // SRS_DIFF
      h.ORTG - a.DRTG,    // ORTG_DIFF
      a.ORTG - h.DRTG,    // DRTG_DIFF
      netH - netA,        // NET_RTG_DIFF
      h.TS - a.TS,        // TS_DIFF
      a.TOV - h.TOV,      // TOV_DIFF
      h.OREB - a.OREB,    // OREB_DIFF
      h.SRS, h.ORTG, h.DRTG, h.TS, h.TOV, h.OREB,
      a.SRS, a.ORTG, a.DRTG, a.TS, a.TOV, a.OREB,
    ];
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
    const raw = buildFeatureVector(homeStats, awayStats);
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

  const api = { buildFeatureVector, preprocess, predictRaw, predict, shapValues, sigmoid };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.NBAModel = api;
})(typeof window !== "undefined" ? window : globalThis);
