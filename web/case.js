import { fmt, html, lifecycle, peers, rank, side, snapshot } from "./model.js";
import { recommendation } from "./assistant.js";

const score = (value) => Number.isFinite(value) ? value.toFixed(4) : "—";
const rounded = (n, digits) => fmt(Number(n.toFixed(digits)));
const duration = (ms) => ms >= 1000
  ? rounded(ms / 1000, 3) + " s"
  : rounded(ms, 3) + " ms";
const percentage = (fraction) => {
  if (fraction > 0 && fraction < 0.00001) return "<0.001%";
  return rounded(100 * fraction, fraction < 0.01 ? 3 : 1) + "%";
};
const features = {
  placements: ["placements", fmt],
  lots: ["initial size", (n) => fmt(n) + " lots"],
  elapsed: ["duration", duration],
  distance: ["distance", (n) => fmt(n) + " ticks"],
};

function sensitivityTests(r) {
  return (r.investigation?.sensitivity ?? []).flatMap((test) => {
    const { feature, actual, alternative, score: changed } = test;
    if (!Object.hasOwn(features, feature) ||
        ![r.score, actual, alternative, changed].every(Number.isFinite)) return [];
    const [name, format] = features[feature];
    const digits = score(r.score) === score(changed) ? 8 : 4;
    if (r.score.toFixed(digits) === changed.toFixed(digits)) return [];
    return [`Changing only ${name} from ${format(actual)} to ${format(alternative)} moves the score from ${r.score.toFixed(digits)} to ${changed.toFixed(digits)}.`];
  });
}

// Text is shared with reports and the assistant. Escape only at the HTML boundary.
export function caseFacts(r, session, books) {
  const reasons = [], counters = [];
  const base = r.investigation?.baseline;
  const noun = side(r.side).toLowerCase();
  const first = r.history?.[0], last = r.history?.at(-1);
  if (r.placements > 1) {
    const change = first && last && first[3] !== last[3]
      ? ` from ${fmt(first[3])} to ${fmt(last[3])}` : "";
    const comparison = base?.count && Number.isFinite(base.multi_count)
      ? ` ${fmt(base.multi_count)} of ${fmt(base.count)} ${noun}s (${percentage(base.multi_count / base.count)}) had multiple placements.` : "";
    reasons.push(`${fmt(r.placements)} placements${change}.${comparison}`);
  }
  if (r.cancel && Number.isFinite(r.elapsed)) {
    const comparison = Number.isFinite(base?.median_ms)
      ? ` Median ${noun} duration was ${duration(base.median_ms)}.` : "";
    reasons.push(`Cancelled after ${duration(r.elapsed / 1e6)}${r.fills === 0 ? " with no resting fills" : ""}.${comparison}`);
  }
  if (first) {
    const view = snapshot(books?.[first[0]] ?? [], r.side, lifecycle([first])[0]);
    if (view.index >= 0)
      reasons.push(`${fmt(first[4])} of ${fmt(view.levels[view.index][1])} lots (${percentage(view.share)}) at ${fmt(first[3])} on placement.`);
  }
  if (Number.isFinite(base?.median_lots) && Number.isFinite(r.lots)) {
    (r.lots > base.median_lots ? reasons : counters)
      .push(`${fmt(r.lots)} lots vs a median ${noun} of ${fmt(base.median_lots)} lots.`);
  }
  if (r.fills > 0) counters.push(`${fmt(r.fills)} resting ${r.fills === 1 ? "fill" : "fills"} recorded.`);
  if (r.aggressor_fills?.length) counters.push(`${fmt(r.aggressor_fills.length)} incoming ${r.aggressor_fills.length === 1 ? "trade" : "trades"}.`);
  if (r.cancel && !r.fills && base?.count && Number.isFinite(base.cancel_no_fill_count))
    counters.push(`${percentage(base.cancel_no_fill_count / base.count)} of ${noun}s ended in cancellation without a resting fill.`);
  const same = peers(r, "same"), other = peers(r, "other");
  if (r.cancel && same != null && other != null && same + other > 0)
    counters.push(`Other withdrawals within ±8 messages · Bids ${fmt(r.side === 1 ? same : other)} · Asks ${fmt(r.side === 1 ? other : same)}.`);
  if (!reasons.length) reasons.push(`Rank #${rank(r.rank)} of ${fmt(session.n_orders)} by model score.`);
  if (!counters.length) counters.push("The feed omits trader identity and intent.");
  return { reasons, counters, sensitivity: sensitivityTests(r)[0] ?? "" };
}

// Histories are capped independently. Never infer intervening fills across a gap.
export function episodeEvents(r) {
  return [r, ...(r.investigation?.related ?? [])].flatMap((order) => {
    const history = order.history ?? [];
    const gap = order.history_total > history.length ? history.length / 2 : -1;
    return lifecycle(history, order.truncated).map((event, i) => ({
      ...event,
      name: gap >= 0 && i >= gap
        ? ({ PLACE: "Placed", TRADE: "Fill" }[event.event] ?? event.name)
        : event.name,
      rank: order.rank, side: order.side, order_id: order.order_id,
    }));
  }).sort((a, b) => a.seq - b.seq);
}

const orderRank = (n) => "#" + html(rank(n));
const sequenceSummary = (e) =>
  `<span class="mono">${html(e.time)}</span>
   <b class="${side(e.side).toLowerCase()}">${orderRank(e.rank)} ${side(e.side)}</b>
   <span>${html(e.name)} · ${fmt(e.qty)} lots at ${fmt(e.price)}</span>
   <span class="small">Seq ${html(e.seq)}</span>`;

function episode(r) {
  const { related = [], window } = r.investigation ?? {};
  if (!r.cancel || r.fills !== 0) return "";
  if (!related.length)
    return `<p class="case-foot small">${window
      ? "No related orders matched in sequences " + fmt(window.start) + "–" + fmt(window.end) + "."
      : "Related-order search unavailable for this lookup."}</p>`;
  const events = episodeEvents(r);
  const omitted = [r, ...related].reduce((total, item) =>
    total + Math.max(0, (item.history_total ?? 0) - (item.history?.length ?? 0)), 0);
  return `<div class="case-related">
    <div class="row"><h2>Related orders</h2><span class="small">Possible links · Ownership unknown</span></div>
    ${related.map((item, index) => `<button class="case-link" data-inspect="${index}">
      <b class="${side(item.side).toLowerCase()}">${orderRank(item.rank)} ${side(item.side)}</b>
      <span>${fmt(item.lots)} lots</span>
      <span>${item.role === "repeat" ? "Similar withdrawal" : "Opposite order with fills"}</span>
      <span class="tiny">Inspect</span>
    </button>`).join("")}
    <details class="case-replay"><summary>Replay episode · ${events.length} events</summary>
      ${omitted ? `<p class="small">${fmt(omitted)} middle events omitted from long histories.</p>` : ""}
      <div class="case-transport">
        <button class="btn" data-move="-1" aria-label="Previous episode event" disabled>Previous</button>
        <input type="range" aria-label="Episode event" min="1" max="${events.length}" value="1">
        <span class="small" data-position>1 / ${events.length}</span>
        <button class="btn" data-move="1" aria-label="Next episode event"${events.length <= 1 ? " disabled" : ""}>Next</button>
      </div>
      <div class="case-list">${events.map((e, i) =>
        `<button class="case-event" data-event="${i}" aria-current="${i === 0}">${sequenceSummary(e)}</button>`
      ).join("")}</div>
      <span class="case-announcer" aria-live="polite" aria-atomic="true"></span>
    </details>
  </div>`;
}

function bullets(items) {
  return `<ul>${items.map((s) => `<li>${html(s)}</li>`).join("")}</ul>`;
}

export function renderCase(r, session, books) {
  const { reasons, counters } = caseFacts(r, session, books);
  const tests = sensitivityTests(r);
  const { action, reason } = recommendation(r, session, books);
  return `<section class="case-review" aria-label="Investigation findings">
    <div class="case-findings">
      <div><h3 class="label ask">Why investigate</h3>${bullets(reasons)}</div>
      <div><h3 class="label bid">Counterevidence</h3>${bullets(counters)}</div>
    </div>
    ${tests.length ? `<div class="case-model"><h3 class="label">Model sensitivity</h3>
      <p>${html(tests[0])}</p>
      <details><summary>How the score changes</summary>
        ${tests.length > 1 ? bullets(tests.slice(1)) : ""}
        <p class="small">Each test changes one input and holds the others fixed. Scores indicate review priority. These tests cannot establish intent.</p>
      </details></div>` : ""}
    <div class="case-suggestion"><strong>Suggested action · ${html(action)}</strong> ${html(reason)}</div>
    ${episode(r)}
  </section>`;
}

export function bindCase(root, r, session, books, inspect) {
  const panel = root.querySelector(".case-review");
  const replay = panel?.querySelector(".case-replay");
  if (!replay) return;
  const slider = replay.querySelector("input"), list = replay.querySelector(".case-list");
  const rows = list.querySelectorAll("[data-event]");
  const move = (index) => {
    index = Math.max(0, Math.min(index, rows.length - 1));
    list.querySelector('[aria-current="true"]').setAttribute("aria-current", "false");
    const row = rows[index];
    row.setAttribute("aria-current", "true");
    slider.value = index + 1;
    replay.querySelector("[data-position]").textContent = `${index + 1} / ${rows.length}`;
    replay.querySelector('[data-move="-1"]').disabled = !index;
    replay.querySelector('[data-move="1"]').disabled = index === rows.length - 1;
    replay.querySelector(".case-announcer").textContent = row.textContent;
    const rect = row.getBoundingClientRect(), box = list.getBoundingClientRect();
    if (rect.top < box.top || rect.bottom > box.bottom)
      list.scrollTop += rect.top - box.top - (box.height - rect.height) / 2;
  };
  slider.oninput = () => move(Number(slider.value) - 1);
  panel.onclick = (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    const target = button.dataset;
    if (target.inspect != null) inspect(r.investigation.related[target.inspect].order_id);
    if (target.move != null) move(Number(slider.value) - 1 + Number(target.move));
    if (target.event != null) move(Number(target.event));
  };
}
