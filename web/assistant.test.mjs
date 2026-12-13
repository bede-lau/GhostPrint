import test from "node:test";
import assert from "node:assert/strict";
import {
  conversation,
  recommendation,
  renderAssistant,
  report,
} from "./assistant.js";
import { caseFacts } from "./case.js";

const session = {
  file_id: "00ee",
  symbol: "TEST",
  model: "v1",
  n_orders: 55000,
};
function example() {
  const same = {
    role: "repeat",
    rank: 25,
    order_id: "q",
    side: -1,
    lots: 5,
    start: 16,
    end: 19,
    fills: 0,
    history: [
      [16, "11:00:05", "PLACE", 13, 5],
      [19, "11:00:09", "CANCEL", 12, 5],
    ],
  };
  const other = {
    role: "opposite",
    rank: 30000,
    order_id: "z",
    side: 1,
    lots: 3,
    start: 17,
    end: 29,
    fills: 1,
    history: [
      [17, "11:00:06", "PLACE", 11, 3],
      [29, "11:01:00", "TRADE", 11, 3],
    ],
  };
  const r = {
    rank: 1,
    order_id: "00ab",
    side: -1,
    lots: 6,
    placements: 2,
    fills: 0,
    elapsed: 4e9,
    start: 10,
    end: 14,
    cancel: true,
    score: 0.911,
    history: [
      [10, "11:00:00", "PLACE", 13, 6],
      [11, "11:00:02", "CANCEL", 13, 6],
      [12, "11:00:02", "PLACE", 12, 6],
      [14, "11:00:04", "CANCEL", 12, 6],
    ],
    investigation: {
      baseline: {
        count: 100,
        multi_count: 8,
        cancel_no_fill_count: 28,
        median_lots: 7,
        median_ms: 900,
      },
      sensitivity: [
        { feature: "placements", actual: 2, alternative: 1, score: 0.062 },
      ],
      window: { start: 0, end: 74 },
      related: [same, other],
    },
  };
  const books = { 10: [...Array(10).fill([null, null]), [13, 30]] };
  return { r, session, books, facts: caseFacts(r, session, books) };
}

test("candidate references, pronouns, next steps and alternatives stay with one case", () => {
  const c = example(),
    ask = conversation(c);
  assert.match(ask("Why this rank?").text, /0.0620/);
  assert.match(ask("tell me more").text, /8 of 100/);
  assert.match(ask("Who might benefit?").text, /#30000/);
  assert.match(
    ask("Did another trader potentially benefit?").text,
    /Possible matches only.*Ownership is unknown/,
  );
  assert.match(ask("When did it trade?").text, /11:01:00/);
  assert.match(ask("What about #30,000?").text, /sequence 29/);
  assert.match(ask("What about #25?").text, /No resting fills/);
  assert.match(ask("What about #24?").text, /outside/);
  assert.match(ask("What weakens the case?").text, /28%/);
  assert.match(ask("What should I do next?").text, /Escalate/);
  assert.match(ask("Who owns it?").text, /cannot establish/);
  assert.match(ask("Show the order book impact").text, /leaves 24 lots/);
  assert.doesNotMatch(conversation(c)("When did it trade?").text, /11:01:00/);
});

test("handler composition stops at first match and accepts another check", () => {
  const ask = conversation(example(), [
    ["test", /audit/, ({ r }) => r.order_id],
    ["skip", /audit/, () => assert.fail()],
  ]);
  assert.equal(ask("audit").text, "00ab");
  assert.match(ask("unknown").text, /I can check/);
});

test("full execution requires complete history, and missing comparisons remain unknown", () => {
  const c = example(),
    r = c.r;
  Object.assign(r, {
    placements: 1,
    cancel: false,
    fills: 1,
    history: [r.history[0], [14, "11:00:04", "TRADE", 13, 6]],
  });
  r.investigation.related = [];
  assert.equal(recommendation(r).action, "Dismiss");
  r.history[1][4] = 2;
  assert.equal(recommendation(r).action, "Defer");
  delete r.investigation;
  assert.match(conversation(c)("How unusual?").text, /unavailable/);
  assert.match(conversation(c)("Who might benefit?").text, /No pattern search/);
  assert.equal(recommendation(r).action, "Defer");
});

test("500 generated cases keep policies independent of labels and isolate report data", () => {
  let seed = 0x429d;
  const draw = (n) =>
    Math.floor(
      ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32) * n,
    );
  for (let i = 0; i < 500; i++) {
    const c = example(),
      r = c.r;
    r.investigation.related = r.investigation.related.filter(() => draw(2));
    r.placements = 1 + draw(4);
    r.rank = draw(20) + 1;
    r.score = draw(100) / 100;
    r.cancel = !!draw(2);
    r.fills = draw(2);
    r.truncated = !!draw(2);
    r.history_total = r.history.length + (r.truncated ? draw(100) + 1 : 0);
    r.aggressor_fills = draw(3) ? [] : [[1, "11:00:00", 1, 11, 4]];
    if (!draw(4)) delete c.books[10];
    c.facts = caseFacts(r, session, c.books);
    const before = JSON.stringify(c);
    const choice = recommendation(r);
    const allow =
      r.cancel &&
      !r.fills &&
      !r.truncated &&
      !r.aggressor_fills.length &&
      r.placements > 1 &&
      r.investigation.related.length === 2;
    assert.equal(choice.action === "Escalate", allow, "seed index " + i);
    const copy = report(c, "Private note " + i, "Defer");
    assert.equal(JSON.stringify(c), before);
    assert.match(copy, /Analyst decision · Defer/);
    assert.ok(copy.includes("Private note " + i));
    assert.equal(copy.includes("events omitted"), r.truncated);
    assert.doesNotMatch(copy, /undefined|NaN|Infinity/);
    const seq = [...copy.matchAll(/^(\d+)   /gm)].map((m) => +m[1]);
    assert.deepEqual(
      seq,
      seq.toSorted((a, b) => a - b),
    );
    const marked = {
      ...r,
      label: draw(2),
      episode_id: "secret",
      score: 1 - r.score,
    };
    assert.deepEqual(recommendation(marked), choice);
    assert.equal(
      report(
        { ...c, r: { ...marked, score: r.score } },
        "Private note " + i,
        "Defer",
      ),
      copy,
    );
    assert.doesNotMatch(
      renderAssistant({ ...marked, rank: "<img onerror=alert(1)>" }),
      /<img|secret/,
    );
  }
});

test("session-wide follow-up excludes local and dissimilar candidates", () => {
  for (let n = 0; n < 150; n++) {
    const c = example();
    c.session = {...session, repeats: Array.from({length: n}, (_,i) => ({
      order_id: String(i), rank: i+10, lots: i%15+1, side: i%2 ? -1 : 1,
      start: i, time: "10:01:00",
    }))};
    const answer = conversation(c)("Have we seen this pattern elsewhere today?");
    const expected = c.session.repeats.filter(x=>x.start>74 && x.side===-1 && x.lots>=3 && x.lots<=12);
    assert.match(answer.text, new RegExp("window, "+expected.length+" asks"));
    assert.deepEqual(answer.links.map(x=>x.rank),expected.slice(0,2).map(x=>x.rank));
  }
});
