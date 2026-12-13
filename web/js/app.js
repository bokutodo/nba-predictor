/* UI for the NBA Playoffs Predictor. Model maths lives in model.js. */
(function () {
  "use strict";

  const M = window.NBAModel;
  const BRAND = window.TEAM_BRANDING;
  const $ = (id) => document.getElementById(id);

  const FEATURE_LABELS = {
    SRS_DIFF: "Overall strength gap",
    ORTG_DIFF: "Home offense vs away defense",
    DRTG_DIFF: "Away offense vs home defense",
    NET_RTG_DIFF: "Net rating difference",
    TS_DIFF: "Shooting efficiency edge",
    TOV_DIFF: "Turnover advantage",
    OREB_DIFF: "Offensive rebounding edge",
    HOME_SRS: "Home overall rating (SRS)",
    HOME_ORTG: "Home offensive rating",
    HOME_DRTG: "Home defensive rating",
    HOME_TS: "Home true shooting %",
    HOME_TOV: "Home turnover rate",
    HOME_OREB: "Home off. rebound %",
    AWAY_SRS: "Away overall rating (SRS)",
    AWAY_ORTG: "Away offensive rating",
    AWAY_DRTG: "Away defensive rating",
    AWAY_TS: "Away true shooting %",
    AWAY_TOV: "Away turnover rate",
    AWAY_OREB: "Away off. rebound %",
  };

  const SLIDERS = ["home-ortg", "home-drtg", "away-ortg", "away-drtg"];
  let DATA = null;

  // ── Helpers ────────────────────────────────────────────────────────────
  const logoUrl = (team) =>
    BRAND[team] ? `https://cdn.nba.com/logos/nba/${BRAND[team].id}/primary/L/logo.svg`
                : "https://cdn.nba.com/logos/nba/nba-logoman_75.png";
  const nick = (team) => team.split(" ").slice(-1)[0];
  const signed = (v, d = 1) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
  const pct = (p) => `${Math.round(p * 100)}%`;
  const poss = (name) => (name.endsWith("s") ? `${name}'` : `${name}'s`);

  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "style") Object.assign(e.style, v);
      else if (k === "class") e.className = v;
      else e.setAttribute(k, v);
    }
    for (const c of children) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    return e;
  }

  function hexToRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function luminance(hex) {
    const [r, g, b] = hexToRgb(hex).map((c) => {
      c /= 255;
      return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  const colorDistance = (a, b) => {
    const [x, y] = [hexToRgb(a), hexToRgb(b)];
    return Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
  };

  /* Team colours readable on the dark background and distinct from each other. */
  function teamColors(home, away) {
    const fix = (c, fallback) => (luminance(c) < 0.03 ? fallback : c);
    const h = fix((BRAND[home] || {}).color || "#ff6b35", "#c9c9c9");
    let a = fix((BRAND[away] || {}).color || "#3a8eff", "#c9c9c9");
    if (colorDistance(h, a) < 90) a = colorDistance(h, "#3a8eff") < 90 ? "#ff6b35" : "#3a8eff";
    return { h, a };
  }

  // ── State <-> URL ──────────────────────────────────────────────────────
  function readState() {
    return {
      home: $("home").value,
      away: $("away").value,
      season: $("season").value,
      adj: Object.fromEntries(SLIDERS.map((id) => [id, parseFloat($(id).value)])),
    };
  }

  function writeHash(s) {
    const p = new URLSearchParams({ home: s.home, away: s.away, season: s.season });
    for (const [k, v] of Object.entries(s.adj)) if (v !== 0) p.set(k, v);
    history.replaceState(null, "", "#" + p.toString());
    const link = $("share-link");
    link.href = location.href;
    link.textContent = location.href;
  }

  function readHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    return Object.fromEntries(p.entries());
  }

  // ── Controls ───────────────────────────────────────────────────────────
  function fillTeams(season, keep) {
    const teams = Object.keys(DATA.teams.seasons[season]).sort();
    for (const id of ["home", "away"]) {
      const sel = $(id);
      const prev = keep[id];
      sel.replaceChildren(...teams.map((t) => el("option", { value: t }, t)));
      if (teams.includes(prev)) sel.value = prev;
    }
    if ($("home").value === $("away").value) {
      $("away").value = teams.find((t) => t !== $("home").value);
    }
  }

  function defaultMatchup(season) {
    const ranked = Object.entries(DATA.teams.seasons[season]).sort((x, y) => y[1].SRS - x[1].SRS);
    return { home: ranked[0][0], away: ranked[1][0] };
  }

  function initControls() {
    const seasons = Object.keys(DATA.teams.seasons).sort().reverse();
    $("season").replaceChildren(...seasons.map((s) =>
      el("option", { value: s }, `${Number(s) - 1}–${String(s).slice(2)}`)));

    const q = readHash();
    const season = seasons.includes(q.season) ? q.season : seasons[0];
    $("season").value = season;
    const def = defaultMatchup(season);
    fillTeams(season, { home: q.home || def.home, away: q.away || def.away });
    for (const id of SLIDERS) if (q[id] !== undefined) $(id).value = q[id];

    $("season").addEventListener("change", () => {
      fillTeams($("season").value, { home: $("home").value, away: $("away").value });
      last = { home: $("home").value, away: $("away").value };
      render();
    });
    // Picking the team already on the other side swaps the two.
    let last = { home: $("home").value, away: $("away").value };
    for (const [side, other] of [["home", "away"], ["away", "home"]]) {
      $(side).addEventListener("change", () => {
        if ($(side).value === $(other).value) $(other).value = last[side];
        last = { home: $("home").value, away: $("away").value };
        render();
      });
    }
    for (const id of SLIDERS) $(id).addEventListener("input", render);
    $("reset").addEventListener("click", () => {
      for (const id of SLIDERS) $(id).value = 0;
      render();
    });

    for (const btn of document.querySelectorAll(".tab")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll(".tab")) {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", on);
          $("tab-" + b.dataset.tab).hidden = !on;
        }
      });
    }
  }

  // ── Rendering ──────────────────────────────────────────────────────────
  function render() {
    const s = readState();
    const season = DATA.teams.seasons[s.season];
    const base = { home: season[s.home], away: season[s.away] };
    const home = Object.assign({}, base.home, {
      ORTG: base.home.ORTG + s.adj["home-ortg"], DRTG: base.home.DRTG + s.adj["home-drtg"],
    });
    const away = Object.assign({}, base.away, {
      ORTG: base.away.ORTG + s.adj["away-ortg"], DRTG: base.away.DRTG + s.adj["away-drtg"],
    });

    for (const id of SLIDERS) $(id + "-out").value = signed(s.adj[id]);
    $("home-adj-title").textContent = `${nick(s.home)} adjustments`;
    $("away-adj-title").textContent = `${nick(s.away)} adjustments`;
    $("home-logo").src = logoUrl(s.home);
    $("away-logo").src = logoUrl(s.away);

    const res = M.predict(DATA.model, home, away);
    const shap = M.shapValues(DATA.model, res.raw);
    const c = teamColors(s.home, s.away);

    renderHeadline(s, res.prob, c);
    renderMetrics(s, home, away);
    renderStatTable(s, home, away, c);
    renderShap(s, shap, c);
    renderH2H(s, c);
    renderRaw(res.raw, shap);

    $("status").hidden = true;
    $("result").hidden = false;
    writeHash(s);
  }

  function renderHeadline(s, p, c) {
    const homeWins = p >= 0.5;
    const winner = homeWins ? s.home : s.away;
    const conf = Math.max(p, 1 - p);
    const label = conf > 0.65 ? "High confidence" : conf > 0.55 ? "Moderate confidence" : "Toss-up";
    const wc = homeWins ? c.h : c.a;

    $("winner-banner").style.borderLeftColor = wc;
    $("winner-logo").src = logoUrl(winner);
    $("winner-name").textContent = winner;
    $("winner-name").style.color = wc;
    $("confidence").textContent = label;

    $("prob-home-logo").src = logoUrl(s.home);
    $("prob-away-logo").src = logoUrl(s.away);
    $("prob-home-name").textContent = `${nick(s.home)} (H)`;
    $("prob-away-name").textContent = `${nick(s.away)} (A)`;
    $("prob-home-name").style.color = c.h;
    $("prob-away-name").style.color = c.a;
    $("bar-home").style.cssText = `width:${(p * 100).toFixed(1)}%;background:${c.h}`;
    $("bar-away").style.cssText = `flex:1;background:${c.a}`;
    $("pct-home").textContent = pct(p);
    $("pct-away").textContent = pct(1 - p);
    $("pct-home").style.color = c.h;
    $("pct-away").style.color = c.a;
  }

  function metricCard(label, value, positive, sub) {
    return el("div", { class: "metric-card" },
      el("div", { class: "metric-label" }, label),
      el("div", { class: "metric-value", style: { color: positive ? "var(--accent)" : "var(--text)" } }, value),
      el("div", { class: "metric-sub" }, sub));
  }

  function renderMetrics(s, h, a) {
    const netH = h.ORTG - h.DRTG, netA = a.ORTG - a.DRTG;
    const [hn, an] = [nick(s.home), nick(s.away)];
    $("metrics").replaceChildren(
      metricCard("Net rating edge (home)", signed(netH - netA), netH > netA,
        `${hn} ${signed(netH)} · ${an} ${signed(netA)}`),
      metricCard("True shooting edge (home)", signed((h.TS - a.TS) * 100) + "%", h.TS > a.TS,
        `${hn} ${(h.TS * 100).toFixed(1)}% · ${an} ${(a.TS * 100).toFixed(1)}%`),
      metricCard("SRS edge (home)", signed(h.SRS - a.SRS, 2), h.SRS > a.SRS,
        `${hn} ${signed(h.SRS, 2)} · ${an} ${signed(a.SRS, 2)}`),
    );
  }

  function renderStatTable(s, h, a, c) {
    const rows = [
      ["Offensive rating", h.ORTG, a.ORTG, false, (v) => v.toFixed(1)],
      ["Defensive rating", h.DRTG, a.DRTG, true, (v) => v.toFixed(1)],
      ["Net rating", h.ORTG - h.DRTG, a.ORTG - a.DRTG, false, (v) => signed(v)],
      ["True shooting %", h.TS, a.TS, false, (v) => (v * 100).toFixed(1) + "%"],
      ["Turnover rate", h.TOV, a.TOV, true, (v) => v.toFixed(1) + "%"],
      ["Off. rebound %", h.OREB, a.OREB, false, (v) => v.toFixed(1) + "%"],
      ["SRS", h.SRS, a.SRS, false, (v) => signed(v, 2)],
    ];
    const head = el("tr", {},
      el("th", {}, "Stat"),
      el("th", { style: { color: c.h } }, `${nick(s.home)} (H)`),
      el("th", { style: { color: c.a } }, `${nick(s.away)} (A)`));
    const body = rows.map(([label, hv, av, lowerBetter, fmt]) => {
      const hBetter = lowerBetter ? hv < av : hv > av;
      const tie = hv === av;
      return el("tr", {},
        el("td", {}, label),
        el("td", { class: hBetter || tie ? "better" : "" }, fmt(hv)),
        el("td", { class: !hBetter || tie ? "better" : "" }, fmt(av)));
    });
    $("stat-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...body));
  }

  function renderShap(s, shap, c) {
    const top = DATA.model.features
      .map((f, i) => ({ f, v: shap[i] }))
      .sort((x, y) => Math.abs(y.v) - Math.abs(x.v))
      .slice(0, 10);
    const max = Math.max(...top.map((d) => Math.abs(d.v)), 1e-9);
    const cells = [];
    for (const d of top) {
      const w = (Math.abs(d.v) / max) * 50;
      const bar = el("div", {
        class: "hbar",
        title: `${d.v >= 0 ? "+" : ""}${d.v.toFixed(3)} log-odds`,
        style: { width: w + "%", left: d.v >= 0 ? "50%" : 50 - w + "%", background: d.v >= 0 ? c.h : c.a },
      });
      cells.push(el("div", { class: "hbar-label" }, FEATURE_LABELS[d.f] || d.f),
                 el("div", { class: "hbar-track" }, bar));
    }
    $("shap-chart").replaceChildren(...cells);
    $("shap-legend").replaceChildren(
      el("span", {}, el("i", { style: { background: c.h } }), `Favours ${nick(s.home)}`),
      el("span", {}, el("i", { style: { background: c.a } }), `Favours ${nick(s.away)}`));
  }

  function renderH2H(s, c) {
    const games = DATA.h2h.games.filter(([, h, a]) =>
      (h === s.home && a === s.away) || (h === s.away && a === s.home));
    $("h2h-title").textContent = `Playoff head-to-head since ${DATA.meta.game_seasons[0]}`;
    if (!games.length) {
      $("h2h-chart").replaceChildren(el("div", { class: "empty" },
        `${nick(s.home)} and ${nick(s.away)} haven't met in the playoffs since ${DATA.meta.game_seasons[0]}.`));
      return;
    }
    const bySeason = new Map();
    let homeTeamWins = 0;
    for (const [season, h, , hw] of games) {
      const win = (h === s.home) === (hw === 1);
      homeTeamWins += win;
      const e = bySeason.get(season) || { w: 0, n: 0 };
      e.w += win; e.n += 1;
      bySeason.set(season, e);
    }
    const seasons = [...bySeason.keys()].sort();
    const cols = seasons.map((yr) => {
      const { w, n } = bySeason.get(yr);
      return el("div", { class: "vbar-col", title: `${yr}: ${nick(s.home)} won ${w} of ${n}` },
        el("div", { class: "vbar-val" }, `${w}–${n - w}`),
        el("div", { class: "vbar", style: { height: (w / n) * 100 + "%", background: c.h } }));
    });
    const chart = el("div", { class: "vbar-chart" }, el("div", { class: "ref" }), ...cols);
    const axis = el("div", { class: "vbar-axis" }, ...seasons.map((yr) => el("span", {}, `'${String(yr).slice(2)}`)));
    const lose = games.length - homeTeamWins;
    const summary = el("div", { class: "h2h-summary" },
      `${nick(s.home)} ${homeTeamWins}–${lose} ${nick(s.away)} in ${games.length} playoff games. ` +
      `Bars show ${poss(nick(s.home))} win share by season; the dashed line is 50%.`);
    $("h2h-chart").replaceChildren(chart, axis, summary);
  }

  function renderRaw(raw, shap) {
    const rows = DATA.model.features
      .map((f, i) => ({ f, raw: raw[i], v: shap[i] }))
      .sort((x, y) => Math.abs(y.v) - Math.abs(x.v))
      .map((d) => el("tr", {},
        el("td", {}, FEATURE_LABELS[d.f] || d.f),
        el("td", {}, d.raw.toFixed(3)),
        el("td", {}, (d.v >= 0 ? "+" : "") + d.v.toFixed(4))));
    $("raw-table").replaceChildren(
      el("thead", {}, el("tr", {}, el("th", {}, "Feature"), el("th", {}, "Value"), el("th", {}, "SHAP (log-odds)"))),
      el("tbody", {}, ...rows));
  }

  function renderGlossary() {
    const card = (g, icon) => el("div", { class: "gloss-card" },
      el("div", { class: "gloss-term" }, g.term),
      el("div", { class: "gloss-abbr" }, g.abbr),
      el("div", { class: "gloss-desc" }, g.desc),
      el("div", { class: "gloss-example" }, `${icon} ${g.example}`));
    $("gloss-tv").replaceChildren(...window.GLOSSARY.filter((g) => g.tv).map((g) => card(g, "📺")));
    $("gloss-model").replaceChildren(...window.GLOSSARY.filter((g) => !g.tv).map((g) => card(g, "💡")));
  }

  function fmtDate(iso) {
    return iso ? new Date(iso).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "—";
  }

  function renderModelInfo() {
    const m = DATA.meta, k = m.metrics;
    const [g0, g1] = m.game_seasons;
    // Training-time counts: daily refreshes can add games the model hasn't been retrained on yet.
    const nTrain = (k && k.n_games) || m.n_games;
    const homeRate = (k && k.home_win_rate) || m.home_win_rate;
    $("subtitle").textContent = `Machine learning · ${g0}–${m.stat_seasons[1]} data`;
    $("model-info").replaceChildren(
      el("div", {}, "Model: XGBoost + LightGBM stack"),
      el("div", {}, `Trained on ${nTrain.toLocaleString()} playoff games`),
      el("div", {}, k ? `CV ROC-AUC ${k.roc_auc.toFixed(3)} ± ${k.roc_auc_std.toFixed(3)}` : ""),
      el("div", {}, `Model trained ${fmtDate(m.model_trained_at)}`),
      el("div", {}, `Data updated ${fmtDate(m.exported_at)}`));

    const about = $("about");
    const parts = [
      el("h3", {}, "How it works"),
      el("p", {}, "Each team is described by its season ratings from Basketball-Reference: SRS, offensive and defensive rating, true shooting %, turnover rate and offensive rebound %. " +
        "From two teams' ratings the model builds 19 features: 7 matchup differences plus each side's raw stats. " +
        "An XGBoost model and a LightGBM model each estimate the home team's win probability, and a logistic regression combines the two."),
      el("p", {}, "Everything runs in your browser. The trained model is exported as plain decision trees, and the page evaluates them directly, so the injury sliders update instantly. " +
        "The SHAP chart explains the XGBoost half of the ensemble, in log-odds."),
      el("h3", {}, "How it's kept up to date"),
      el("p", {}, "A GitHub Actions pipeline runs daily: it pulls the latest stats from Basketball-Reference, rebuilds the features, runs the test suite and republishes this site. " +
        "Once a week it also retrains the model, with 40 Optuna tuning trials per model and time-series cross-validation, before publishing."),
      el("h3", {}, "How good is it?"),
    ];
    if (k) {
      parts.push(el("p", {}, `Five-fold time-series cross-validation: each fold trains on earlier games and is scored on later ones. ` +
        `The home team wins ${(homeRate * 100).toFixed(1)}% of these games, so that is the baseline to beat.`));
      const rows = k.folds.map((f, i) => el("tr", {},
        el("td", {}, `Fold ${i + 1}`), el("td", {}, f.roc_auc.toFixed(3)), el("td", {}, f.log_loss.toFixed(3)), el("td", {}, f.f1.toFixed(3))));
      rows.push(el("tr", {}, el("th", {}, "Mean"), el("th", {}, `${k.roc_auc.toFixed(3)} ± ${k.roc_auc_std.toFixed(3)}`),
        el("th", {}, k.log_loss.toFixed(3)), el("th", {}, k.f1.toFixed(3))));
      parts.push(el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", {}, "ROC-AUC"), el("th", {}, "Log-loss"), el("th", {}, "F1"))),
        el("tbody", {}, ...rows)));
      parts.push(el("p", {}, "Playoff games are noisy. Treat the probabilities as tendencies, not certainties."));
    }
    about.replaceChildren(el("div", { class: "about" }, ...parts));
  }

  // ── Boot ───────────────────────────────────────────────────────────────
  async function load(name) {
    const r = await fetch(`data/${name}.json`, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${name}.json: HTTP ${r.status}`);
    return r.json();
  }

  async function main() {
    // Hide logos the CDN can't serve rather than showing a broken image.
    for (const img of document.querySelectorAll("img")) {
      img.addEventListener("error", () => img.classList.add("no-logo"));
      img.addEventListener("load", () => img.classList.remove("no-logo"));
    }
    renderGlossary();
    try {
      const [model, teams, h2h, meta] = await Promise.all(["model", "teams", "h2h", "meta"].map(load));
      DATA = { model, teams, h2h, meta };
    } catch (err) {
      $("status").textContent = `Couldn't load the model data (${err.message}).`;
      $("status").classList.add("error");
      return;
    }
    renderModelInfo();
    initControls();
    render();
  }

  main();
})();
