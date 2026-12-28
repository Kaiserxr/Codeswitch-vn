// Browser copy of the features in src/tagger.py. If one changes, change the other.
(function (root) {
  const normalize = (s) => s.normalize("NFC").replace(/\u2019/g, "'");
  const stripAccents = (s) =>
    s.replace(/đ/g, "d").replace(/Đ/g, "D").normalize("NFD").replace(/\p{Mn}/gu, "");

  // Splits text into words and the characters between them, in order.
  function split(text) {
    const s = normalize(text), parts = [];
    let end = 0;
    for (const m of s.matchAll(/[\p{L}\p{N}_À-ỹ']+/gu)) {
      if (m.index > end) parts.push({ text: s.slice(end, m.index) });
      parts.push({ text: m[0], word: true });
      end = m.index + m[0].length;
    }
    if (end < s.length) parts.push({ text: s.slice(end) });
    return parts;
  }

  // Each feature is [name, group]; the groups are what the page explains.
  function wordFeatures(words, i, lexicon, common) {
    const w = words[i].toLowerCase(), before = words[i - 1], after = words[i + 1];
    const f = new Map([["word=" + w, "word"]]);
    if (stripAccents(w) !== w) f.set("has_vn_mark", "mark");
    if (lexicon) {
      if (common.has(w)) f.set("common_en", "common");
      if (before !== undefined && common.has(before.toLowerCase())) f.set("prev_common_en", "near");
      if (after !== undefined && common.has(after.toLowerCase())) f.set("next_common_en", "near");
    }
    const chars = Array.from("<" + w + ">");
    for (let n = 1; n <= 3; n++)
      for (let j = 0; j + n <= chars.length; j++) f.set(`ng${n}=` + chars.slice(j, j + n).join(""), "letters");
    f.set("prev=" + (before === undefined ? "<START>" : before.toLowerCase()), "near");
    f.set("next=" + (after === undefined ? "<END>" : after.toLowerCase()), "near");
    return f;
  }

  // Models with two labels have one weight per clue: positive points to Vietnamese, negative to English.
  // Models with three labels have a weight for each. Clues then compare Vietnamese with English, or,
  // for a word labeled OTHER, compare OTHER with the runner-up.
  const LABELS = ["EN", "OTHER", "VI"];
  function tagThree(model, features) {
    const total = [...model.bias], groups = {};
    for (const [name, group] of features) {
      const g = (groups[group] ||= [0, 0, 0]);
      if (!Object.hasOwn(model.weights, name)) continue;
      model.weights[name].forEach((w, k) => { g[k] += w; total[k] += w; });
    }
    const best = total.indexOf(Math.max(...total));
    const right = best === 1 ? 1 : 2, left = best === 1 ? (total[0] > total[2] ? 0 : 2) : 0;
    const clues = { letters: 0, word: 0, mark: 0, near: 0, common: 0 };
    for (const k in groups) clues[k] = groups[k][right] - groups[k][left];
    return {
      label: LABELS[best], sure: 1 / total.reduce((s, x) => s + Math.exp(x - total[best]), 0),
      clues, bias: model.bias[right] - model.bias[left], left: LABELS[left], right: LABELS[right],
    };
  }

  function tagWords(model, words, common) {
    return words.map((_, i) => {
      if (Array.isArray(model.bias)) return tagThree(model, wordFeatures(words, i, model.lexicon, common));
      const clues = { letters: 0, word: 0, mark: 0, near: 0, common: 0 };
      let score = model.bias;
      for (const [name, group] of wordFeatures(words, i, model.lexicon, common)) {
        const w = Object.hasOwn(model.weights, name) ? model.weights[name] : 0;
        clues[group] += w;
        score += w;
      }
      const vi = 1 / (1 + Math.exp(-score));
      return { label: score > 0 ? "VI" : "EN", sure: Math.max(vi, 1 - vi), clues, bias: model.bias, left: "EN", right: "VI" };
    });
  }

  root.Tagger = { split, tagWords };
})(globalThis);
