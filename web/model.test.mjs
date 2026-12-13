import test from "node:test";
import assert from "node:assert/strict";
import { key, lifecycle, nextOrder, snapshot, peers, html } from "./model.js";

// Repeatable inputs with seed and case index for reproduction.
function property(name, check) {
  test(name, () => {
    let seed = 0x051eed;
    const draw = (n) => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return Math.floor((seed / 2 ** 32) * n);
    };
    for (let i = 0; i < 500; i++) {
      try {
        check(draw);
      } catch (error) {
        error.message += " (case " + i + ")";
        throw error;
      }
    }
  });
}

property(
  "a review moves to the next undecided original rank, wrapping at most once",
  (draw) => {
    const rows = Array.from({ length: draw(51) }, (_, i) =>
      Object.freeze({
        order_id: "00" + i,
        rank: i + 1,
        score: draw(3),
        future_field: draw(4),
      }),
    );
    const done = new Set(rows.filter(() => draw(3)).map((r) => r.order_id));
    const pos = draw(rows.length + 1) - 1;
    const expected = [...rows.slice(pos + 1), ...rows.slice(0, pos + 1)].find(
      (r) => !done.has(r.order_id),
    );
    assert.equal(
      nextOrder(Object.freeze(rows), rows[pos]?.order_id ?? "outside", done),
      expected,
    );
  },
);
property(
  "model, session and opaque ID form a reversible key with no delimiter collisions",
  (draw) => {
    const tokens = ["0", "1", "e", '"', ":", "/", "é", "💬", "\\", "\n"];
    const string = () =>
      Array.from(
        { length: 1 + draw(15) },
        () => tokens[draw(tokens.length)],
      ).join("");
    const [model, file_id, id] = [string(), string(), string()];
    const serialized = key({ model, file_id, added: draw(100) }, id);
    assert.deepEqual(JSON.parse(serialized.slice("ghostprint:".length)), [
      model,
      file_id,
      id,
    ]);
    assert.notEqual(serialized, key({ model, file_id: file_id + id }, ""));
    assert.notEqual(serialized, key({ model: model + "0", file_id }, id));
    assert.doesNotMatch(html(id), /[<>"']/);
  },
);
property(
  "depth subtraction conserves lots and never mutates a different level, side or source",
  (draw) => {
    const book = Array.from({ length: 20 }, (_, i) =>
      Object.freeze([i % 10, 1 + draw(1000)]),
    );
    const i = draw(20),
      sign = i < 10 ? 1 : -1,
      [level, total] = book[i];
    const lots = 1 + draw(total),
      event = { level, lots };
    const { levels, index, share } = snapshot(
      Object.freeze(book),
      sign,
      event,
      true,
    );
    assert.equal(index, i);
    assert.equal(share, lots / total);
    levels.forEach(([p, q], j) =>
      assert.deepEqual([p, q + (i === j ? lots : 0)], book[j]),
    );
    for (const invalid of [
      null,
      { level, lots: total + 1 },
      { level, lots: null },
      { level: 11, lots },
    ]) {
      const result = snapshot(book, sign, invalid, true);
      assert.equal(result.index, -1);
      assert.deepEqual(result.levels, book);
    }
  },
);
property(
  "resting fills decrement the current spell, amendments replace the remainder, cancellations close it",
  (draw) => {
    const h = [],
      expected = [];
    let lots = 0;
    for (let i = 0; i < 50; i++) {
      const event =
        lots === 0 ? "PLACE" : ["TRADE", "AMEND", "CANCEL"][draw(3)];
      const qty =
        event === "TRADE"
          ? 1 + draw(lots)
          : event === "CANCEL"
            ? lots
            : 1 + draw(120);
      lots = event === "TRADE" || event === "CANCEL" ? lots - qty : qty;
      expected.push(lots);
      h.push([i, "09:30:00.000", event, 100, qty]);
    }
    assert.deepEqual(
      lifecycle(h).map((e) => e.lots),
      expected,
    );
  },
);
property(
  "only complete peer counts support the stated withdrawal window",
  (draw) => {
    const a = draw(9),
      b = draw(9);
    const row = {
      peer_same_count_before_8: a,
      peer_same_count_after_8: b,
      peer_other_count_after_8: draw(9),
    };
    assert.equal(peers(row, "same"), a + b);
    assert.equal(peers(row, "other"), null);
  },
);
