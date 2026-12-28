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

  // Positive scores point to Vietnamese, negative ones to English.
  function tagWords(model, words, common) {
    return words.map((_, i) => {
      const clues = { letters: 0, word: 0, mark: 0, near: 0, common: 0 };
      let score = model.bias;
      for (const [name, group] of wordFeatures(words, i, model.lexicon, common)) {
        const w = Object.hasOwn(model.weights, name) ? model.weights[name] : 0;
        clues[group] += w;
        score += w;
      }
      const vi = 1 / (1 + Math.exp(-score));
      return { label: score > 0 ? "VI" : "EN", sure: Math.max(vi, 1 - vi), clues, bias: model.bias };
    });
  }

  root.Tagger = { split, tagWords };
})(globalThis);
