// Random forest exported by src/pm/export.py
const Pump = (() => {
  function inputs(m, r) {
    const [air, process, speed, torque, wear] = m.sensors.map((s) => Number(r[s]));
    const numbers = [air, process, speed, torque, wear, process - air, torque * 2 * Math.PI * speed / 60, torque * wear];
    // scikit-learn compares 32-bit values, so round the same way
    return [...numbers.map((v, i) => (v - m.mean[i]) / m.scale[i]), ...m.types.map((t) => (t === r.Type ? 1 : 0))].map(Math.fround);
  }
  function score(m, r) {
    const x = inputs(m, r), f = m.forest;
    let total = 0;
    for (let i of f.roots) {
      while (f.feature[i] >= 0) i = x[f.feature[i]] <= f.threshold[i] ? f.left[i] : f.right[i];
      total += f.value[i];
    }
    return total / f.roots.length;
  }
  function effects(m, r) {
    const base = score(m, r);
    return ["Type", ...m.sensors].map((c) => ({ reading: c, value: r[c], typical: m.typical[c], effect: base - score(m, { ...r, [c]: m.typical[c] }) }))
      .sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));
  }
  const unseen = (m, r) => ["Type", ...m.sensors].filter((c) => c === "Type" ? !m.types.includes(r[c])
    : Number(r[c]) < m.ranges[c][0] || Number(r[c]) > m.ranges[c][1]);
  function problem(m, r) {
    const v = m.sensors.map((s) => (String(r[s] ?? "").trim() === "" ? NaN : Number(r[s])));
    if (!v.every(Number.isFinite)) return "missing or non-numeric reading";
    if (v[0] <= 0 || v[1] <= 0) return "temperature must be above 0 K";
    if (v.slice(2).some((n) => n < 0)) return "negative speed, torque or wear";
    return "";
  }
  function batch(m, rows) {
    const missing = ["Type", ...m.sensors].filter((c) => !rows.length || !(c in rows[0]));
    if (missing.length) throw new Error("Missing columns: " + missing.join(", "));
    const scored = [], rejected = [];
    rows.forEach((r, row) => {
      const reason = problem(m, r);
      if (reason) return rejected.push({ row, reason });
      const s = score(m, r);
      scored.push({ row, score: Number(s.toFixed(4)), alert: s > m.cutoff, inspect: unseen(m, r).join(", ") });
    });
    return { scored, rejected };
  }
  return { score, effects, unseen, batch };
})();
if (typeof module !== "undefined") module.exports = Pump;
