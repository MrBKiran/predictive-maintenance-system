const PRESETS = {
  "Typical reading": {},
  "Hard, slow cut": { "Rotational speed [rpm]": 1300, "Torque [Nm]": 65 },
  "Worn tool": { "Tool wear [min]": 215, "Torque [Nm]": 58 },
};

loadData().then((m) => {
  const reading = { ...m.typical };
  const pct = (v) => Math.round(v * 100) + "%";
  const shown = (v) => (typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 1 }) : v);
  const fields = {}, readouts = {};

  fields.Type = el("select", { onchange: (e) => { reading.Type = e.target.value; render(); } }, m.types.map((t) => el("option", { value: t }, t)));
  $(".controls").append(
    el("div", { class: "row", style: "margin-bottom:16px" }, Object.entries(PRESETS).map(([name, p]) =>
      el("button", { type: "button", onclick: () => { Object.assign(reading, m.typical, p); render(); } }, name))),
    el("label", {}, "Product quality (L low, M medium, H high)", fields.Type),
    ...m.sensors.map((s) => {
      const [min, max] = m.ranges[s];
      readouts[s] = el("span", {});
      fields[s] = el("input", { type: "range", min, max, step: /temperature|Torque/.test(s) ? 0.1 : 1,
        oninput: (e) => { reading[s] = Number(e.target.value); render(); } });
      return el("label", {}, s + ": ", readouts[s], fields[s]);
    }),
    el("p", { class: "small muted" }, "Sliders cover the values seen in training."));

  function render() {
    for (const [k, f] of Object.entries(fields)) f.value = reading[k];
    for (const [k, r] of Object.entries(readouts)) r.textContent = shown(reading[k]);
    const s = Pump.score(m, reading), effects = Pump.effects(m, reading);
    const biggest = Math.max(...effects.map((e) => Math.abs(e.effect)), 0.01);
    $("#result").replaceChildren(
      el("div", { class: "figure" }, s.toFixed(2)),
      el("p", {}, s > m.cutoff ? `Alert: the failure score is above the cut-off of ${m.cutoff.toFixed(2)}.` : `No alert: the failure score is not above the cut-off of ${m.cutoff.toFixed(2)}.`),
      el("p", { class: "small muted" }, "The score runs from 0 to 1. It ranks readings by risk and is not a probability."),
      el("h3", {}, "What moves this score, compared with a typical reading"),
      table(["Reading", "Effect on score", "Now", "Typical"], effects.map((e) => [e.reading,
        el("span", {}, el("span", { class: "bar", style: `display:inline-block;height:10px;border-radius:3px;margin-right:8px;width:${(Math.abs(e.effect) / biggest) * 90}px;background:${e.effect > 0 ? "var(--accent)" : "var(--s1)"}` }),
          Math.abs(e.effect) < 0.005 ? "no real change" : `${e.effect > 0 ? "raises" : "lowers"} by ${Math.abs(e.effect).toFixed(2)}`), shown(e.value), shown(e.typical)])));
  }

  const report = el("div", {});
  $("#batch").append(el("label", { class: "field" }, "Score a CSV file with the AI4I column names. It stays in your browser.",
    el("input", { type: "file", accept: ".csv,text/csv", onchange: async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        const { scored, rejected } = Pump.batch(m, parseCSV(await file.text()));
        scored.sort((a, b) => b.score - a.score);
        report.replaceChildren(
          el("p", {}, `${scored.length} scored, ${scored.filter((r) => r.alert).length} alerts, ${rejected.length} rejected.`),
          el("button", { type: "button", class: "primary", onclick: () => download("alerts.csv", toCSV(scored)) }, "Download scores"),
          table(["Row", "Score", "Alert", "Outside training range"], scored.slice(0, 20).map((r) => [r.row + 1, r.score.toFixed(2), r.alert ? "yes" : "no", r.inspect])),
          rejected.length ? table(["Rejected row", "Reason"], rejected.slice(0, 20).map((r) => [r.row + 1, r.reason])) : "");
      } catch (err) { report.replaceChildren(el("p", { class: "error" }, err.message)); }
    } })), report);

  const c = m.test.confusion, names = { TWF: "Tool wear", HDF: "Heat", PWF: "Power", OSF: "Overstrain", RNF: "Random" };
  $("#evidence").append(el("h2", {}, "How well it works"),
    el("p", {}, `On ${(c.tn + c.fp + c.fn + c.tp).toLocaleString("en-US")} readings the model never saw, it caught ${c.tp} of ${c.tp + c.fn} failures and raised ${c.fp} false alarms.`),
    table(["Failure type", "Caught"], Object.entries(m.test.by_type).filter(([, v]) => v.failures).map(([k, v]) => [names[k], `${v.caught} of ${v.failures}`])),
    el("p", { style: "margin-top:12px" }, `Some failures count under more than one type. Trained on earlier rows and tested on the last ones, it caught only ${pct(m.later_rows.recall)}, so treat the first figure as optimistic.`));
  render();
});
