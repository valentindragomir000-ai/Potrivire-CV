// Calculul caracteristicilor unei perechi CV–anunț, identic cu notebook-ul (TF-IDF sklearn: lowercase, fără stop words, unigrame+bigrame, sublinear tf, L2)
(function (root) {
  function makeCore(D) {
    const vix = new Map(D.vocab.map((t, i) => [t, i]));
    const stop = new Set(D.stop);
    const jobs = D.jobs.map(j => ({ ...j, vm: new Map(j.v[0].map((k, i) => [k, j.v[1][i]])), tm: new Map(j.t[0].map((k, i) => [k, j.t[1][i]])) }));
    const clean = s => String(s).replace(/\s+/g, " ").trim();
    function vec(text) {
      const toks = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(t => !stop.has(t));
      const terms = toks.slice();
      for (let i = 0; i + 1 < toks.length; i++) terms.push(toks[i] + " " + toks[i + 1]);
      const tf = new Map();
      for (const t of terms) { const k = vix.get(t); if (k !== undefined) tf.set(k, (tf.get(k) || 0) + 1); }
      const v = new Map(); let n = 0;
      for (const [k, c] of tf) { const w = (1 + Math.log(c)) * D.idf[k]; v.set(k, w); n += w * w; }
      n = Math.sqrt(n) || 1;
      for (const [k, w] of v) v.set(k, w / n);
      return v;
    }
    const dot = (a, b) => { let s = 0; const [x, y] = a.size < b.size ? [a, b] : [b, a]; for (const [k, w] of x) { const u = y.get(k); if (u) s += w * u; } return s; };
    function featuresForText(raw) {
      const t = clean(raw), v = vec(t), h = vec(t.slice(0, 200));
      const embMean = D.mean[4];
      return jobs.map(j => {
        const top = j.top; let ov = 0; for (const k of top) if (v.has(k)) ov++;
        return [dot(v, j.vm), dot(h, j.tm), ov / Math.max(top.length, 1), Math.abs(Math.log(t.length / j.len)), embMean];
      });
    }
    return { jobs, featuresForText, clean };
  }
  if (typeof module !== "undefined") module.exports = makeCore; else root.makeCore = makeCore;
})(this);
