"use client";
import { Queue } from "./Queue";
import { useState, useRef, useEffect } from "react";
import {
  Scan,
  Search as SearchIcon,
  Camera,
  ArrowUpRight,
  ChartNoAxesColumn,
  GitBranch,
  ScanSearch,
  Layers,
  ChevronRight,
  Check,
  TriangleAlert,
  Download,
  Box,
  X,
  ArrowLeft,
  FileText,
  LoaderCircle,
} from "lucide-react";
import { boot, embed, photoSearch, repo, root, type Report } from "./inference";
import { type Hit, codes, unique } from "./rank";

type Catalog = Awaited<ReturnType<typeof boot>>;
const initial = "Anker power bank A1263";
const presets = [
  initial,
  "Anker power bank A1366",
  "Anker power bank A1264",
  "Ninja Foodi OP300",
  "BlendJet 2 blender",
  "Fitbit Ionic",
];
const date = (s: string) =>
  new Date(s + "T00:00Z").toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
const pct = (x: number) => (100 * x).toFixed(1) + "%";
function title(hit: Hit) {
  return hit.doc.name.replace(/\s+\(model [^)]+ only\)$/i, "");
}
function Thumb({ c, h }: { c: Catalog; h: Hit }) {
  const url = c.photos.get(h.doc.id);
  const [failed, setFailed] = useState("");
  return url && failed !== url ? (
    <img
      alt={h.doc.name}
      src={url}
      onError={async (e) => {
        const el = e.currentTarget;
        if (el.dataset.retry) {
          setFailed(url);
          return;
        }
        el.dataset.retry = "1";
        await new Promise((resolve) => setTimeout(resolve, 450));
        if (el.isConnected && el.getAttribute("src") === url)
          el.src = url + "?retry=1";
      }}
    />
  ) : (
    <span className="fallback">
      <FileText aria-hidden />
      CPSC
    </span>
  );
}
function Marked({ s, terms }: { s: string; terms: string[] }) {
  return (
    <>
      {s
        .split(/([a-z0-9]+)/gi)
        .map((w, i) =>
          terms.includes(w.toLowerCase()) ? <mark key={i}>{w}</mark> : w,
        )}
    </>
  );
}
function save(hit: Hit, query: string, release: string) {
  const out = JSON.stringify(
    {
      release,
      query,
      notice: hit.doc.id,
      source: hit.doc.url,
      description: hit.doc.text,
      matched_terms: hit.found,
      missing_identifiers: hit.absent,
      review:
        "Verify model, dates and serial range in the official notice. This record does not establish applicability or safety.",
    },
    null,
    2,
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([out], { type: "application/json" }));
  a.download = "review-" + hit.doc.id + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function Evidence({
  hit: h,
  c,
  query,
  similar,
}: {
  hit: Hit;
  c: Catalog;
  query: string;
  similar: () => void;
}) {
  const d = h.doc,
    id = codes(query),
    miss = h.absent.length > 0;
  const good = !miss && id.length > 0,
    terms = good ? id : h.found.filter((t) => t.length > 3);
  const status = h.image
    ? "Visual lead only"
    : miss
      ? h.absent.join(", ").toUpperCase() + " absent from this notice"
      : good
        ? id.join(", ").toUpperCase() + " appears in this notice"
        : "Compare the product label";
  const note = h.image
    ? "Compare identifiers in the official notice. Similar shapes alone cannot establish a match."
    : miss
      ? "A similar name is not enough. Check the label and search the official database."
      : /serial/i.test(d.text)
        ? "Check the serial number and eligibility details in the official notice."
        : "Confirm the model and any date or lot restrictions with the official source.";
  const [expanded, setExpanded] = useState(false);
  const limit = Math.max(
    310,
    Math.min(450, d.text.indexOf(". ", 310) + 1 || 350),
  );
  const summary =
    d.text.length > limit && !expanded
      ? d.text.slice(0, limit).trimEnd() + "…"
      : d.text;
  return (
    <article className="evidence">
      <div className="evtop">
        <span>
          Notice {d.id.slice(0, 2)}-{d.id.slice(2)} <i>·</i> {date(d.date)}
        </span>
        <button
          className="plain"
          onClick={() => save(h, query, c.report.release)}
        >
          <Download />
          Export review
        </button>
      </div>
      <div className="product">
        <div className="hero">
          <Thumb c={c} h={h} />
          {c.photos.has(d.id) && (
            <button
              onClick={similar}
              title="Run a visual search on this notice photo"
            >
              <ScanSearch />
              Find similar
            </button>
          )}
        </div>
        <div className="identity">
          <h2>{title(h)}</h2>
          <div className={"status " + (miss ? "warn" : "")}>
            {good ? <Check /> : miss ? <TriangleAlert /> : <Scan />}
            <strong>{status}</strong>
          </div>
          <p>{note}</p>
          <a
            className="primary"
            target="_blank"
            rel="noopener noreferrer"
            href={d.url}
          >
            Open CPSC notice <ArrowUpRight />
          </a>
        </div>
      </div>
      <div className="excerpt">
        <h3>Source evidence</h3>
        <p>
          <Marked s={summary} terms={terms} />
        </p>
        {d.text.length > limit && (
          <button className="link" onClick={() => setExpanded(!expanded)}>
            {expanded ? "Show less" : "Read full description"}
          </button>
        )}
      </div>
      <details className="why">
        <summary>
          <Layers />
          Why this result?
          <ChevronRight />
        </summary>
        {h.image ? (
          <p>
            MobileNetV3 image cosine {h.sem.toFixed(3)} across{" "}
            {c.gallery.length} reference photos. A photo from the gallery can
            retrieve itself.
          </p>
        ) : (
          <>
            <p>
              BM25 score <b>{h.bm.toFixed(2)}</b> · MiniLM cosine{" "}
              <b>{h.sem.toFixed(3)}</b> · Matching terms{" "}
              <b>
                {h.found.length}/{unique(query).length}
              </b>
            </p>
            <p>
              The reranker weighs lexical and semantic evidence alongside model
              codes. These values rank notices. They do not measure product
              safety.
            </p>
          </>
        )}
      </details>
    </article>
  );
}
function Evaluation({ r, back }: { r: Report; back: () => void }) {
  return (
    <section className="report">
      <button className="plain" onClick={back}>
        <ArrowLeft />
        Back to review
      </button>
      <h1>How reliable is the search?</h1>
      <p>
        We hid the photo captions from the index and asked the system to find
        their original notices. The test uses {r.test.queries} distinct 2026
        queries against {r.test.documents.toLocaleString("en-US")} notices. The
        ranker learned from 2022–24 data. We reserved 2025 for validation.
      </p>
      <table>
        <thead>
          <tr>
            <th>Retrieval method</th>
            <th>First result</th>
            <th>Top five</th>
            <th>MRR@10</th>
          </tr>
        </thead>
        <tbody>
          {(["bm25", "dense", "hybrid"] as const).map((m, i) => (
            <tr key={i}>
              <td>
                {
                  [
                    "Keyword · BM25",
                    "Embedding · MiniLM",
                    "Hybrid · learned reranker",
                  ][i]
                }
              </td>
              <td>{pct(r.test[m].r1)}</td>
              <td>{pct(r.test[m].r5)}</td>
              <td>{r.test[m].mrr10.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Queue release={r.release} />
      <h2>What the numbers mean</h2>
      <p>
        Hybrid search retrieved the source first in{" "}
        {Math.round(r.test.hybrid.r1 * r.test.queries)} cases. The paired 95%
        bootstrap interval for its first-result improvement over BM25 is{" "}
        {r.test.delta_r1_ci95.map((v) => (v * 100).toFixed(1)).join(" to ")}{" "}
        percentage points. That interval includes zero. Same-source captions are
        easier than many seller listings.
      </p>
      <div className="split">
        <div>
          <h3>Photo retrieval</h3>
          <p>
            {pct(r.vision.top5)} top-five recall on {r.vision.queries} alternate
            CPSC photos across {r.vision.gallery} references. Use photos to
            narrow the search, then verify the label.
          </p>
        </div>
        <div>
          <h3>On-device inference</h3>
          <p>
            INT8 reduced the text encoder from{" "}
            {(r.encoder.fp32_bytes / 1e6).toFixed(1)} to{" "}
            {(r.encoder.int8_bytes / 1e6).toFixed(1)} MB. On the same index, the
            two query encoders agreed on {pct(r.test.fp32_query_agreement)} of
            first results.
          </p>
        </div>
      </div>
      <a
        className="primary"
        href={repo + "/blob/main/docs/queries.json"}
        target="_blank"
        rel="noreferrer"
      >
        Inspect all test queries <ArrowUpRight />
      </a>
    </section>
  );
}
export default function Page() {
  const [c, setC] = useState<Catalog>(),
    [q, setQ] = useState(initial),
    [submitted, setSubmitted] = useState(initial);
  const [hits, setHits] = useState<Hit[]>([]),
    [active, setActive] = useState(0),
    [report, setReport] = useState(false);
  const [busy, setBusy] = useState("Loading notice index"),
    [error, setError] = useState(""),
    [mode, setMode] = useState<"hybrid" | "keyword" | "dense">("hybrid");
  const [isPhoto, setPhoto] = useState(false),
    [elapsed, setElapsed] = useState<number>();
  const vector = useRef<ArrayLike<number>>(new Float32Array()),
    picker = useRef<HTMLInputElement>(null);
  useEffect(() => {
    let alive = true;
    boot()
      .then((x) => {
        if (!alive) return;
        setC(x);
        setReport(window.location.hash === "#report");
        vector.current = x.examples[initial];
        setHits(x.engine.rank(initial, vector.current));
        setBusy("");
      })
      .catch(() => {
        if (alive) {
          setError("Could not load the notice index. Refresh to retry.");
          setBusy("");
        }
      });
    return () => {
      alive = false;
    };
  }, []);
  const run = async (input: string) => {
    if (!c || busy) return;
    const query = input.trim();
    if (!unique(query).length) {
      setError("Enter a product name or model number");
      return;
    }
    setQ(query);
    setError("");
    setBusy("Running MiniLM in this browser");
    try {
      const start = performance.now();
      const v = Object.hasOwn(c.examples, query)
        ? c.examples[query]
        : await embed(query);
      const newHits = c.engine.rank(query, v, "hybrid");
      vector.current = v;
      setSubmitted(query);
      setHits(newHits);
      setActive(0);
      setMode("hybrid");
      setPhoto(false);
      setElapsed(Math.round(performance.now() - start));
    } catch {
      setError(
        "Search failed. Check your connection and try again. The first model download is 23 MB.",
      );
    } finally {
      setBusy("");
    }
  };
  async function photo(file: File | string) {
    if (!c || busy) return;
    setBusy("Comparing photos locally");
    setError("");
    try {
      const blob =
        typeof file === "string" ? await (await fetch(file)).blob() : file;
      const next = await photoSearch(c, blob);
      setSubmitted("Photo comparison");
      setQ("");
      setPhoto(true);
      setHits(next);
      setActive(0);
      setElapsed(undefined);
    } catch (e) {
      setError(
        e instanceof Error && e.message.startsWith("Choose")
          ? e.message
          : "Photo search failed. Try a smaller JPEG or PNG.",
      );
    } finally {
      setBusy("");
    }
  }
  function showReport(active: boolean) {
    setReport(active);
    history.replaceState(
      null,
      "",
      location.pathname + location.search + (active ? "#report" : ""),
    );
    window.scrollTo(0, 0);
  }
  const picked = hits[active];
  const change = (next: typeof mode) => {
    if (!c) return;
    setMode(next);
    setHits(c.engine.rank(submitted, vector.current, next));
    setActive(0);
    setElapsed(undefined);
  };
  return (
    <>
      <header>
        <nav>
          <button
            className="brand"
            onClick={() => {
              showReport(false);
              if (c) void run(initial);
            }}
          >
            <span className="logo">
              <Scan />
            </span>
            RecallLens
          </button>
          <div className="tabs">
            <button aria-pressed={!report} onClick={() => showReport(false)}>
              Review desk
            </button>
            <button
              aria-pressed={report}
              onClick={() => showReport(true)}
              disabled={!c}
            >
              <ChartNoAxesColumn />
              Model report
            </button>
          </div>
          <a className="git" href={repo} target="_blank" rel="noreferrer">
            <GitBranch />
            GitHub
            <ArrowUpRight />
          </a>
        </nav>
      </header>
      <main>
        {report && c ? (
          <Evaluation r={c.report} back={() => showReport(false)} />
        ) : (
          <>
            <div className="intro">
              <h1>Find a product recall</h1>
              <p>
                Compare a listing with{" "}
                {c ? c.engine.docs.length.toLocaleString("en-US") : ""} U.S.
                consumer product notices from January 2022 through November
                2026.
              </p>
            </div>
            <div
              className="searchArea"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const file = e.dataTransfer.files[0];
                if (file) void photo(file);
              }}
            >
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void run(q);
                }}
              >
                <SearchIcon className="searchIcon" />
                <input
                  aria-label="Product or model"
                  maxLength={150}
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  placeholder={
                    isPhoto
                      ? "Verify a model number from the label"
                      : "Brand, product or model number"
                  }
                />
                {q && (
                  <button
                    type="button"
                    className="clear"
                    aria-label="Clear search"
                    onClick={() => setQ("")}
                  >
                    <X />
                  </button>
                )}
                <input
                  hidden
                  ref={picker}
                  type="file"
                  aria-label="Product photo"
                  accept="image/jpeg,image/png,image/webp"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void photo(f);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  title="Compare a product photo on your device"
                  aria-label="Search by photo"
                  className="camera"
                  disabled={!!busy}
                  onClick={() => picker.current?.click()}
                >
                  <Camera />
                  <span>Photo</span>
                </button>
                <button type="submit" disabled={!!busy} className="primary">
                  {busy ? <LoaderCircle /> : "Search"}
                </button>
              </form>
              <div className="samples">
                <span>Try</span>
                {presets.map((s, i) => (
                  <button
                    key={s}
                    disabled={!!busy}
                    aria-pressed={!isPhoto && s === submitted}
                    onClick={() => void run(s)}
                  >
                    {
                      [
                        "A1263",
                        "A1366",
                        "A1264",
                        "Ninja Foodi",
                        "BlendJet",
                        "Fitbit",
                      ][i]
                    }
                  </button>
                ))}
                <button
                  disabled={!!busy}
                  onClick={() => void photo(root + "/photos/sample-25247.png")}
                >
                  Sample photo
                </button>
              </div>
            </div>
            <div role="status">
              {error && <p className="warning">{error}</p>}
              {busy && <p className="working">{busy}…</p>}
            </div>
            {c && picked && (
              <>
                <div className="subbar">
                  <h3>
                    {isPhoto ? "Photo candidates" : "Ranked notices"}{" "}
                    <span>{hits.length}</span>
                  </h3>
                  <div className="select">
                    {isPhoto ? (
                      <button
                        className="link"
                        onClick={() => void run(q || initial)}
                      >
                        <ArrowLeft /> Text search
                      </button>
                    ) : (
                      <>
                        {elapsed !== undefined && <small>{elapsed} ms</small>}
                        <select
                          aria-label="Ranking method"
                          value={mode}
                          disabled={!!busy}
                          onChange={(e) =>
                            change(e.target.value as typeof mode)
                          }
                        >
                          <option value="hybrid">Hybrid ranking</option>
                          <option value="keyword">Keyword only</option>
                          <option value="dense">Embedding only</option>
                        </select>
                      </>
                    )}
                  </div>
                </div>
                {!isPhoto && hits.every((h) => !h.found.length) && (
                  <p className="warning">
                    No exact term overlap. These are suggestions only.
                  </p>
                )}
                <div className="work">
                  <aside aria-label="Results">
                    {hits.map((h, i) => (
                      <button
                        key={h.doc.id}
                        className="result"
                        aria-pressed={i === active}
                        onClick={() => setActive(i)}
                      >
                        <span className="thumb">
                          <Thumb c={c} h={h} />
                        </span>
                        <span className="rowtext">
                          <strong>{title(h)}</strong>
                          <small>
                            {date(h.doc.date)} <i>·</i>{" "}
                            {isPhoto
                              ? "Visual"
                              : h.absent.length
                                ? "Check code"
                                : codes(submitted).length
                                  ? "Code found"
                                  : h.found.length + " terms"}
                          </small>
                        </span>
                        <ChevronRight />
                      </button>
                    ))}
                  </aside>
                  <Evidence
                    key={picked.doc.id + submitted}
                    c={c}
                    hit={picked}
                    query={submitted}
                    similar={() => void photo(c.photos.get(picked.doc.id)!)}
                  />
                </div>
              </>
            )}
          </>
        )}
      </main>
      <footer>
        <p>
          Research demo · Search runs on your device. A result or a missing
          match cannot establish product safety.
        </p>
        <a target="_blank" rel="noreferrer" href="https://www.cpsc.gov/Recalls">
          Check current CPSC notices <ArrowUpRight />
        </a>
      </footer>
    </>
  );
}
