/* UI for the NBA Playoffs Predictor. Model maths lives in model.js. */
(function () {
  "use strict";

  const M = window.NBAModel;
  const BRAND = window.TEAM_BRANDING;
  const $ = (id) => document.getElementById(id);

  const SLIDERS = ["home-ortg", "home-drtg", "away-ortg", "away-drtg"];
  let DATA = null;

  // ── Helpers ────────────────────────────────────────────────────────────
  const logoUrl = (team) =>
    BRAND[team] ? `https://cdn.nba.com/logos/nba/${BRAND[team].id}/primary/L/logo.svg`
                : "https://cdn.nba.com/logos/nba/nba-logoman_75.png";
  const nick = (team) => team.split(" ").slice(-1)[0];
  const signed = (v, d = 1) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
  const pct = (p) => `${Math.round(p * 100)}%`;
  const label = (f) => {
    const i = DATA.model.features.indexOf(f);
    return (DATA.model.labels && DATA.model.labels[i]) || f;
  };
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
  /* Fill both pickers for a season. Each starts on a "Select a team" placeholder
     unless `keep` names a team that played that season. */
  function fillTeams(season, keep) {
    const teams = Object.keys(DATA.teams.seasons[season]).sort();
    for (const id of ["home", "away"]) {
      const placeholder = el("option", { value: "", disabled: "" }, "Select a team…");
      $(id).replaceChildren(placeholder, ...teams.map((t) => el("option", { value: t }, t)));
      $(id).value = teams.includes(keep[id]) ? keep[id] : "";
    }
    if ($("home").value && $("home").value === $("away").value) $("away").value = "";
  }

  function initControls() {
    const seasons = Object.keys(DATA.teams.seasons).sort().reverse();
    $("season").replaceChildren(...seasons.map((s) =>
      el("option", { value: s }, `${Number(s) - 1}–${String(s).slice(2)}`)));

    const q = readHash();
    const season = seasons.includes(q.season) ? q.season : seasons[0];
    $("season").value = season;
    // No teams preselected: a plain URL opens on the "select two teams" screen.
    fillTeams(season, { home: q.home, away: q.away });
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
    for (const id of SLIDERS) $(id + "-out").value = signed(s.adj[id]);
    for (const side of ["home", "away"]) {
      $(side + "-adj-title").textContent = s[side] ? `${nick(s[side])} adjustments` : `${side === "home" ? "Home" : "Away"} adjustments`;
      const logo = $(side + "-logo");
      if (s[side]) logo.src = logoUrl(s[side]);
      else { logo.removeAttribute("src"); logo.classList.add("no-logo"); }
    }
    if (!s.home || !s.away) {
      $("status").hidden = true;
      $("result").hidden = true;
      $("start").hidden = false;
      history.replaceState(null, "", location.pathname + location.search);  // keep the URL clean
      return;
    }
    $("start").hidden = true;

    const season = DATA.teams.seasons[s.season];
    const base = { home: season[s.home], away: season[s.away] };
    const home = Object.assign({}, base.home, {
      ORTG: base.home.ORTG + s.adj["home-ortg"], DRTG: base.home.DRTG + s.adj["home-drtg"],
    });
    const away = Object.assign({}, base.away, {
      ORTG: base.away.ORTG + s.adj["away-ortg"], DRTG: base.away.DRTG + s.adj["away-drtg"],
    });

    const res = M.predict(DATA.model, home, away);
    const shap = M.shapValues(DATA.model, res.raw);
    const c = teamColors(s.home, s.away);

    renderHeadline(s, res.prob, c);
    renderMetrics(s, home, away);
    renderStatTable(s, home, away, c);
    renderShap(s, shap, c);
    renderSeries(s, home, away, c);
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
    const confLabel = conf > 0.65 ? "High confidence" : conf > 0.55 ? "Moderate confidence" : "Toss-up";
    const wc = homeWins ? c.h : c.a;

    $("winner-banner").style.borderLeftColor = wc;
    $("winner-logo").src = logoUrl(winner);
    $("winner-name").textContent = winner;
    $("winner-name").style.color = wc;
    $("confidence").textContent = confLabel;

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
      ["Regular-season win %", h.WPCT, a.WPCT, false, (v) => (v * 100).toFixed(1) + "%"],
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
      cells.push(el("div", { class: "hbar-label" }, label(d.f)),
                 el("div", { class: "hbar-track" }, bar));
    }
    $("shap-chart").replaceChildren(...cells);
    $("shap-legend").replaceChildren(
      el("span", {}, el("i", { style: { background: c.h } }), `Favours ${nick(s.home)}`),
      el("span", {}, el("i", { style: { background: c.a } }), `Favours ${nick(s.away)}`));
  }

  /* Best-of-7 with the selected home team holding home-court advantage. */
  function renderSeries(s, home, away, c) {
    const r = M.predictSeries(DATA.model, home, away);
    const [hn, an] = [nick(s.home), nick(s.away)];
    const fav = r.aWins >= 0.5 ? { name: hn, p: r.aWins, color: c.h } : { name: an, p: 1 - r.aWins, color: c.a };
    $("series-summary").replaceChildren(
      el("div", { class: "series-headline" },
        el("span", { style: { color: fav.color } }, fav.name), ` win the series ${pct(fav.p)} of the time`),
      el("div", { class: "series-sub" },
        `${hn} have home court (games 1, 2, 5, 7). Per game: ${hn} win ${pct(r.pAHome)} at home, ` +
        `${pct(r.pAAway)} away. Games are treated as independent.`));
    // Series scores from the home team's side: 4-0 ... 4-3, then 3-4 ... 0-4.
    const outcomes = [
      ...r.a.map((p, i) => ({ score: `4–${i}`, text: `${hn} in ${4 + i}`, p, color: c.h })),
      ...r.b.map((p, i) => ({ score: `${i}–4`, text: `${an} in ${4 + i}`, p, color: c.a })).reverse(),
    ];
    const max = Math.max(...outcomes.map((o) => o.p), 1e-9);
    $("series-chart").replaceChildren(...outcomes.map((o) =>
      el("div", { class: "vbar-col", title: `${o.text}: ${(o.p * 100).toFixed(1)}%` },
        el("div", { class: "vbar-val" }, pct(o.p)),
        el("div", { class: "vbar", style: { height: (o.p / max) * 100 + "%", background: o.color } }))));
    $("series-axis").replaceChildren(...outcomes.map((o) => el("span", {}, o.score)));
    $("series-legend").replaceChildren(
      el("span", {}, el("i", { style: { background: c.h } }), `${hn} win series`),
      el("span", {}, el("i", { style: { background: c.a } }), `${an} win series`));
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
        el("td", {}, label(d.f)),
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
      el("p", {}, "Each team is described by its regular-season numbers from Basketball-Reference: SRS, offensive and defensive rating, true shooting %, turnover rate, offensive rebound % and win %. " +
        `From two teams' numbers the model builds ${DATA.model.features.length} features: matchup differences plus each side's raw stats. ` +
        "An XGBoost model and a LightGBM model each estimate the home team's win probability, and a logistic regression combines the two."),
      el("p", {}, "Everything runs in your browser. The trained model is exported as plain decision trees, and the page evaluates them directly, so the injury sliders update instantly. " +
        "The SHAP chart explains the XGBoost half of the ensemble, in log-odds."),
      el("p", {}, "The series forecast runs the single-game model for both venues and adds up every way a best-of-7 can play out, with the selected home team hosting games 1, 2, 5 and 7."),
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
      const o = k.oof;
      if (o) {
        parts.push(el("h3", {}, "Accuracy and calibration"));
        parts.push(el("p", {}, `Across the ${o.n.toLocaleString()} games predicted out of sample, the model picks the winner ` +
          `${(o.accuracy * 100).toFixed(1)}% of the time, against ${(o.baseline_accuracy * 100).toFixed(1)}% for always picking the home team. ` +
          `Its Brier score is ${o.brier.toFixed(3)} (lower is better; a constant ${(o.baseline_accuracy * 100).toFixed(0)}% forecast scores ${o.baseline_brier.toFixed(3)}).`));
        parts.push(calibrationChart(o.calibration));
        parts.push(el("p", { class: "caption" }, "Calibration: games grouped by predicted home-win probability. Points on the diagonal mean " +
          "the probabilities can be taken at face value; point size shows how many games fall in each group."));
      }
      const live = m.live;
      if (live && live.n > 0) {
        parts.push(el("h3", {}, "Since the last retrain"));
        parts.push(el("p", {}, `${live.n} playoff game${live.n === 1 ? "" : "s"} played after ${fmtDate(live.since)}, which the model has not trained on: ` +
          `it picked ${(live.accuracy * 100).toFixed(1)}% correctly (home team: ${(live.baseline_accuracy * 100).toFixed(1)}%).`));
      }
      parts.push(el("p", {}, "Playoff games are noisy. Treat the probabilities as tendencies, not certainties."));
    }
    about.replaceChildren(el("div", { class: "about" }, ...parts));
  }

  /* Reliability diagram as inline SVG. Values come from our own metrics.json. */
  function calibrationChart(bins) {
    const L = 52, R = 12, T = 10, B = 40, S = 270;   // margins and plot size
    const W = L + S + R, H = T + S + B;
    const x = (v) => L + v * S, y = (v) => T + (1 - v) * S;
    const maxN = Math.max(...bins.map((b) => b.n));
    const pts = bins.map((b) => `${x(b.mean_pred).toFixed(1)},${y(b.win_rate).toFixed(1)}`).join(" ");
    const ticks = [0, 0.25, 0.5, 0.75, 1];
    const svg = `<svg viewBox="0 0 ${W} ${H}" class="calib" role="img" aria-label="Calibration chart">
      ${ticks.map((t) => `<line x1="${x(t)}" y1="${y(0)}" x2="${x(t)}" y2="${y(1)}" class="grid"/>
        <line x1="${x(0)}" y1="${y(t)}" x2="${x(1)}" y2="${y(t)}" class="grid"/>
        <text x="${x(t)}" y="${y(0) + 15}" text-anchor="middle">${t * 100}%</text>
        <text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${t * 100}%</text>`).join("")}
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" class="diag"/>
      <polyline points="${pts}" class="line"/>
      ${bins.map((b) => `<circle cx="${x(b.mean_pred)}" cy="${y(b.win_rate)}" r="${(3 + 7 * Math.sqrt(b.n / maxN)).toFixed(1)}" class="dot">
        <title>Predicted ${(b.mean_pred * 100).toFixed(0)}%, home team won ${(b.win_rate * 100).toFixed(0)}% (${b.n} games)</title></circle>`).join("")}
      <text x="${L + S / 2}" y="${H - 6}" text-anchor="middle" class="axis-title">Predicted home-win probability</text>
      <text x="12" y="${T + S / 2}" text-anchor="middle" class="axis-title" transform="rotate(-90 12 ${T + S / 2})">Actual home-win rate</text>
    </svg>`;
    const wrap = el("div", { class: "calib-wrap" });
    wrap.innerHTML = svg;
    return wrap;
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
