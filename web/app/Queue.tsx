import { useState } from "react";
import replay from "./budget.json";

export function Queue({ release }: { release: string }) {
  const [budget, setBudget] = useState(50);
  if (release !== replay.release) throw Error("Incompatible queue replay");
  const n = replay.model.length,
    errors = replay.model[n - 1];
  const rows: [string, number, string][] = [
    ["Learned priority", replay.model[budget - 1], "#166a51"],
    ["Closest scores first", replay.margin[budget - 1], "#a73922"],
    ["Dropout spread", replay.spread[budget - 1], "#58657a"],
    ["Random expectation", (errors * budget) / n, "#a3aaa3"],
  ];
  return (
    <section className="queue" aria-labelledby="queue-title">
      <h2 id="queue-title">Which results deserve a second look?</h2>
      <p>
        Replay {n} searches in the test set. The first result was wrong {errors}{" "}
        times. Choose how many to inspect and compare how many errors each
        review order catches.
      </p>
      <div className="capacity">
        <label htmlFor="volume">Review budget</label>
        <output htmlFor="volume">
          {budget} of {n} searches
        </output>
      </div>
      <input
        type="range"
        id="volume"
        min={1}
        max={n}
        value={budget}
        onChange={(e) => setBudget(Number(e.target.value))}
      />
      <div className="tracks" aria-live="polite">
        {rows.map(([label, v, color], i) => (
          <div className="track" key={label}>
            <span>{label}</span>
            <div className="rail" aria-hidden>
              <div
                style={{ width: (v / errors) * 100 + "%", background: color }}
              />
            </div>
            <strong>
              {i === 3 ? v.toFixed(1) : v} / {errors}
            </strong>
          </div>
        ))}
      </div>
      <details>
        <summary>How review order is determined</summary>
        <p>
          A small neural network learned from 373 searches in 2025. Learned
          priority uses the mean error score across 64 dropout passes. Dropout
          spread uses their standard deviation. The simpler rule reviews small
          gaps between the first two scores first. Random expectation is an
          analytical average.
        </p>
        <p>
          The replay orders the same held-out searches. An error means the first
          result differs from the source of a caption. This experiment measures
          ranking errors, never product risk.
        </p>
      </details>
    </section>
  );
}
