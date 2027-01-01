import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { Search, tokenize, codes } from "../app/rank";
const data = (name: string) =>
  JSON.parse(readFileSync("public/index/" + name + ".json", "utf8"));
const binary = readFileSync("public/index/text.bin");
const vectors = new Float32Array(
  binary.buffer,
  binary.byteOffset,
  binary.byteLength / 4,
);
const search = new Search(data("notices"), vectors, data("fusion"));
test("Python to TypeScript parity on the release", () => {
  for (const { q, vector, ids } of JSON.parse(
    readFileSync("../docs/parity.json", "utf8"),
  )) {
    assert.deepEqual(
      search.rank(q, vector).map((h) => h.doc.id),
      ids,
    );
  }
});
test("WordPiece truncation and mixed identifiers", () => {
  assert.deepEqual(codes("Anker A1263 a1263 USB 1000"), ["a1263"]);
  assert.deepEqual(
    tokenize("A1263 XXX", { a: 3, "##12": 5, "##63": 9 }),
    [101, 3, 5, 9, 100, 102],
  );
  assert.equal(tokenize("xyz ".repeat(200), {}).length, 96);
});
test("reject malformed inputs", () => {
  assert.throws(() => search.rank("!", new Float32Array(384)));
  assert.throws(() =>
    search.photos([], new Float32Array(), new Float32Array(5)),
  );
  assert.throws(() => new Search([], vectors, data("fusion")));
});
