import { Search, tokenize, type Notice, type Params } from "./rank";
export const root = process.env.NEXT_PUBLIC_BASE_PATH || "";
export const repo = "https://github.com/AdwaiT-ctrl/recall-lens";
async function get(path: string) {
  const r = await fetch(root + "/" + path);
  if (!r.ok) throw Error("Could not load " + path);
  return r;
}
async function json<T>(path: string): Promise<T> {
  return (await get(path)).json();
}
const floats = async (path: string) =>
  new Float32Array(await (await get(path)).arrayBuffer());
type Summary = { r1: number; r5: number; mrr10: number };
export type Report = {
  test: {
    queries: number;
    documents: number;
    bm25: Summary;
    dense: Summary;
    hybrid: Summary;
    delta_r1_ci95: number[];
    average_precision: number;
    fp32_query_agreement: number;
  };
  vision: { gallery: number; queries: number; top1: number; top5: number };
  release: string;
  encoder: { int8_bytes: number; fp32_bytes: number };
};
export async function boot() {
  const [docs, matrix, params, gallery, report, examples] = await Promise.all([
    json<Notice[]>("index/notices.json"),
    floats("index/text.bin"),
    json<Params>("index/fusion.json"),
    json<string[][]>("index/gallery.json"),
    json<Report>("index/release.json"),
    json<Record<string, number[]>>("index/examples.json"),
  ]);
  return {
    engine: new Search(docs, matrix, params),
    gallery,
    photos: new Map(
      gallery.map(([id, name]) => [id, root + "/photos/" + name]),
    ),
    report,
    examples,
  };
}
async function runtime(kind: "vision" | "text") {
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.wasmPaths = new URL(root + "/ort/", window.location.origin).href;
  ort.env.wasm.numThreads = 1;
  const model = await ort.InferenceSession.create(
    root + "/models/" + kind + ".onnx",
    { executionProviders: ["wasm"] },
  );
  return { ort, model };
}
let text: ReturnType<typeof runtime> | undefined,
  vision: ReturnType<typeof runtime> | undefined;
export async function embed(q: string) {
  try {
    const [{ ort, model }, vocab] = await Promise.all([
      (text ??= runtime("text")),
      json<Record<string, number>>("models/vocab.json"),
    ]);
    const ids = tokenize(q, vocab);
    const tensor = (values: number[]) =>
      new ort.Tensor(
        "int64",
        BigInt64Array.from(values.map((n) => BigInt(n))),
        [1, ids.length],
      );
    const y = await model.run({
      ids: tensor(ids),
      mask: tensor(ids.map(() => 1)),
    });
    return y.embedding.data as Float32Array;
  } catch (err) {
    text = undefined;
    throw err;
  }
}
export async function photoSearch(
  c: Awaited<ReturnType<typeof boot>>,
  blob: Blob,
) {
  if (
    blob.size > 10_000_000 ||
    !["image/jpeg", "image/png", "image/webp"].includes(blob.type)
  )
    throw Error("Choose a JPEG, PNG or WebP under 10 MB");
  const img = await createImageBitmap(blob);
  if (img.width * img.height > 20000000) {
    img.close();
    throw Error("Choose a photo under 20 megapixels");
  }
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 224;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, 224, 224);
  img.close();
  const rgba = ctx.getImageData(0, 0, 224, 224).data;
  const n = 224 * 224,
    pixels = new Float32Array(n * 3);
  for (let p = 0; p < n; p++)
    for (let k = 0; k < 3; k++)
      pixels[p + k * n] =
        (rgba[p * 4 + k] / 255 - [0.485, 0.456, 0.406][k]) /
        [0.229, 0.224, 0.225][k];
  try {
    const [{ ort, model }, matrix] = await Promise.all([
      (vision ??= runtime("vision")),
      floats("index/vision.bin"),
    ]);
    const y = await model.run({
      pixels: new ort.Tensor("float32", pixels, [1, 3, 224, 224]),
    });
    return c.engine.photos(c.gallery, matrix, y.feature.data as Float32Array);
  } catch (err) {
    vision = undefined;
    throw err;
  }
}
