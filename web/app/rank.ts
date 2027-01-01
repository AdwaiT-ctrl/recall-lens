export type Notice = {
  id: string;
  name: string;
  text: string;
  url: string;
  date: string;
  photo: string;
};
export type Hit = {
  doc: Notice;
  bm: number;
  sem: number;
  score: number;
  found: string[];
  absent: string[];
  image?: boolean;
};
export type Params = { weights: number[]; bias: number; top: number };
export const words = (q: string) => q.toLowerCase().match(/[a-z0-9]+/g) ?? [];
export const unique = (q: string) => Array.from(new Set<string>(words(q)));
export const codes = (q: string) =>
  unique(q).filter((t) => t.length >= 4 && /[0-9]/.test(t) && /[a-z]/.test(t));
const dot = (a: ArrayLike<number>, b: ArrayLike<number>, start = 0) => {
  let v = 0;
  for (let j = 0; j < b.length; j++) v += a[start + j] * b[j];
  return v;
};
const top = (scores: number[], limit: number) =>
  scores
    .map((_, i) => i)
    .sort((i, j) => scores[j] - scores[i] || i - j)
    .slice(0, limit);
export function tokenize(input: string, vocab: Record<string, number>) {
  const ids: number[] = [101];
  for (const word of input
    .normalize("NFD")
    .replace(/\p{Mn}/gu, "")
    .toLowerCase()
    .match(/[a-z0-9]+|[^\sa-z0-9]/g) ?? []) {
    let start = 0;
    const pieces: number[] = [];
    while (start < word.length) {
      let end = word.length;
      for (; end > start; end--) {
        const piece = (start ? "##" : "") + word.slice(start, end);
        if (Object.hasOwn(vocab, piece)) {
          pieces.push(vocab[piece]);
          break;
        }
      }
      if (end === start) {
        pieces.splice(0, pieces.length, 100);
        break;
      }
      start = end;
    }
    ids.push(...pieces);
    if (ids.length >= 95) break;
  }
  return [...ids.slice(0, 95), 102];
}
export class Search {
  docs: Notice[];
  vectors: Float32Array;
  model: Params;
  terms: Map<string, number>[];
  names: Set<string>[];
  scale: number[];
  freq = new Map<string, number>();
  constructor(docs: Notice[], vectors: Float32Array, model: Params) {
    this.docs = docs;
    this.vectors = vectors;
    this.model = model;
    if (docs.length * 384 !== vectors.length || model.weights.length !== 6)
      throw Error("Incompatible index");
    this.names = docs.map((d) => new Set<string>(words(d.name)));
    const lens: number[] = [];
    this.terms = docs.map((d) => {
      const terms = words(d.name + " " + d.text);
      lens.push(terms.length);
      const m = new Map<string, number>();
      for (const t of terms) m.set(t, (m.get(t) ?? 0) + 1);
      for (const t of m.keys()) this.freq.set(t, 1 + (this.freq.get(t) ?? 0));
      return m;
    });
    const mean = lens.reduce((a, b) => a + b, 0) / docs.length;
    this.scale = lens.map((l) => 1.2 * (0.25 + (0.75 * l) / mean));
  }
  rank(
    q: string,
    v: ArrayLike<number>,
    mode: "hybrid" | "keyword" | "dense" = "hybrid",
  ): Hit[] {
    const terms = unique(q),
      ids = codes(q);
    if (!terms.length || v.length !== 384)
      throw Error("Enter a product name or model number");
    const bm = this.terms.map((row, i) =>
      terms.reduce((s, t) => {
        const f = row.get(t) ?? 0;
        return f
          ? s +
              (Math.log((1 + this.docs.length) / (this.freq.get(t)! + 0.5)) *
                f *
                2.2) /
                (f + this.scale[i])
          : s;
      }, 0),
    );
    const sem = this.docs.map((d, i) => dot(this.vectors, v, i * 384));
    const pool = new Set([
      ...top(bm, this.model.top),
      ...top(sem, this.model.top),
    ]);
    return [...pool]
      .sort((a, b) => a - b)
      .map((i) => {
        const row = this.terms[i],
          found = terms.filter((t) => row.has(t)),
          absent = ids.filter((t) => !row.has(t));
        const features = [
          Math.log1p(bm[i]),
          sem[i],
          found.length / terms.length,
          terms.filter((t) => this.names[i].has(t)).length / terms.length,
          (ids.length - absent.length) / Math.max(1, ids.length),
          Number(absent.length > 0),
        ];
        const score =
          mode === "keyword"
            ? bm[i]
            : mode === "dense"
              ? sem[i]
              : dot(features, this.model.weights) + this.model.bias;
        return {
          doc: this.docs[i],
          score,
          bm: bm[i],
          sem: sem[i],
          found,
          absent,
        };
      })
      .sort((a, b) => b.score - a.score)
      .slice(0, 5);
  }
  photos(gallery: string[][], matrix: Float32Array, v: Float32Array): Hit[] {
    if (v.length !== 576 || matrix.length !== v.length * gallery.length)
      throw Error("Incompatible gallery");
    const mag = Math.sqrt(dot(v, v)) || 1;
    const sim = gallery.map((_, i) => dot(matrix, v, i * v.length) / mag);
    return top(sim, 5).map((i) => ({
      doc: this.docs.find((d) => d.id === gallery[i][0])!,
      bm: 0,
      sem: sim[i],
      score: sim[i],
      image: true,
      found: [],
      absent: [],
    }));
  }
}
