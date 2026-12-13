import { test } from "node:test";
import assert from "node:assert/strict";
import { caseFacts, episodeEvents, renderCase } from "./case.js";

const session = { n_orders: 1000 };
const selected = {
  rank: 3, side: -1, lots: 412, elapsed: 616493000, score: 0.905317,
  order_id: "a", placements: 2, cancel: true, fills: 0,
  history: [[4, "10:00:00.000000", "PLACE", 2177, 412],
    [9, "10:00:00.300000", "CANCEL", 2177, 412],
    [10, "10:00:00.300000", "PLACE", 2175, 412],
    [14, "10:00:00.616493", "CANCEL", 2175, 412]],
  investigation: {
    baseline: {count: 58554, multi_count: 81, median_lots: 556, median_ms: 2029.75, cancel_no_fill_count: 48063},
    sensitivity: [{feature: "placements", actual: 2, alternative: 1, score: 0.044769}],
    related: [], window: {start: 0, end: 68},
  },
};

test("facts distinguish observed quantities, comparisons and hypothetical scores", () => {
  const book = Array.from({length: 20}, () => [null, null]);
  book[10] = [2177, 4169];
  const facts = caseFacts(selected, session, {4: book});
  assert.match(facts.reasons.join(" "), /0.138%/);
  assert.match(facts.reasons.join(" "), /9.9%/);
  assert.match(facts.counters.join(" "), /556 lots/);
  assert.match(facts.sensitivity, /0.9053 to 0.0448/);
  assert.doesNotMatch(facts.sensitivity, /%/);
  assert.doesNotMatch(renderCase({...selected, investigation: undefined}, session, {}), /NaN|undefined|0.138%/);
  assert.doesNotMatch(renderCase({...selected, cancel: false}, session, {}), /No related orders matched/);
});

test("generated episode interleavings preserve all visible events and their source", () => {
  let seed = 0x5afee;
  const draw = n => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) % n;
  for (let i = 0; i < 500; i++) {
    const orders = Array.from({length: 1 + draw(5)}, (_, j) => ({
      order_id: String(j), rank: j + 1, side: draw(2) ? 1 : -1, history: [],
    }));
    const expected = [];
    const count = 1 + draw(90);
    for (let seq = 0; seq < count; seq++) {
      const order = orders[draw(orders.length)];
      const event = [seq, "11:59:59.000000", order.history.length ? "TRADE" : "PLACE", 31, 20];
      order.history.push(event);
      expected.push([order.order_id, order.side, ...event]);
    }
    const r = {...orders[0], investigation: {related: orders.slice(1).reverse()}};
    const input = JSON.stringify(r);
    assert.deepEqual(episodeEvents(r).map(e =>
      [e.order_id, e.side, e.seq, e.time, e.event, e.price, e.qty]), expected, "case " + i);
    assert.equal(JSON.stringify(r), input);
  }
});

test("missing history discloses gaps and never invents a completed trade", () => {
  const related = [{order_id: "'><img>", rank: 10, side: 1, history_total: 6,
    history: [[5, "<img>", "PLACE", 4, 10], [11, "12:00:00", "TRADE", 4, 10]]}];
  const r = {...selected, investigation: {...selected.investigation, related}};
  assert.equal(episodeEvents(r).find(e => e.seq === 11).name, "Fill");
  const markup = renderCase(r, session, {});
  assert.match(markup, /4 middle events omitted/);
  assert.doesNotMatch(markup, /<img>/);
});
