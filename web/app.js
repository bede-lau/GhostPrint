import {get, exportCSV} from "./transport.js";
import {renderCase, bindCase, caseFacts} from "./case.js";
import {renderAssistant, bindAssistant} from "./assistant.js";
import {
  fmt,
  html,
  rank,
  side,
  lifecycle,
  snapshot,
  key,
  nextOrder,
  peers,
} from "./model.js";
import { depth, comparison } from "./charts.js";

const $ = (selector) => document.querySelector(selector);
const search = $(".search input"),
  budget = $("#budget"),
  toolbar = $(".toolbar span");
const actions = ["Defer", "Dismiss", "Escalate"];
const url = (id) => "/api/sessions/" + encodeURIComponent(id);
const label = (s) =>
  [
    s.symbol,
    new Date(s.date + "T00:00:00Z").toLocaleDateString("en-GB", {
      day: "numeric",
      month: "short",
      year: "numeric",
      timeZone: "UTC",
    }),
  ].join(" · ");
const score = (r) => (Number.isFinite(r.score) ? r.score.toFixed(4) : "—");
const distance = (r) =>
  r.distance == null ? "Unknown distance" : fmt(r.distance) + " ticks away";
const duration = (r) =>
  Number.isFinite(r.elapsed)
    ? fmt(Math.round(r.elapsed / 1e3) / 1000) + " ms"
    : "—";
let data,
  selected,
  events,
  step,
  before,
  extra,
  answer,
  loadId = 0,
  searchId = 0,
  revealId = 0;
const decisions = new Map(),
  undo = [];
const rows = () => data.orders.slice(0, Number(budget.value));
const reviewing = () =>
  location.hash !== "#validation" || !data.session.validation;
function read(row) {
  try {
    const d = JSON.parse(localStorage.getItem(key(data.session, row.order_id)));
    if (actions.includes(d?.action)) decisions.set(row.order_id, d);
  } catch {
    $("#status").textContent = "Some decisions could not be loaded.";
  }
}
function write(row, d) {
  const k = key(data.session, row.order_id);
  try {
    if (d) localStorage.setItem(k, JSON.stringify(d));
    else localStorage.removeItem(k);
    if (d) decisions.set(row.order_id, d);
    else decisions.delete(row.order_id);
    return true;
  } catch {
    toolbar.textContent = "Storage unavailable. Decision unchanged.";
    return false;
  }
}
function decide(action) {
  const old = decisions.get(selected.order_id);
  if (!write(selected, { action, note: $("#note").value })) return;
  drafts.delete(selected.order_id);
  undo.push({ row: selected, old, books: extra });
  if (undo.length > 50) undo.shift();
  const next = nextOrder(rows(), selected.order_id, decisions);
  toolbar.textContent =
    "#" +
    rank(selected.rank) +
    " · " +
    action +
    (next ? "" : " · Queue complete");
  show(next ?? selected);
}
$(".undo").onclick = () => {
  const last = undo.at(-1);
  if (!last || !write(last.row, last.old)) return;
  undo.pop();
  drafts.delete(last.row.order_id);
  toolbar.textContent = "Undid #" + rank(last.row.rank);
  extra = last.books;
  show(last.row);
};

function queue() {
  const top = rows();
  const visible = top.includes(selected) ? top : [selected, ...top];
  $(".pill").textContent =
    top.filter((r) => decisions.has(r.order_id)).length + " reviewed";
  $(".undo").disabled = !undo.length;
  $(".queue").innerHTML = visible
    .map((r, i) => {
      const state = decisions.get(r.order_id),
        h = r.history ?? [];
      const terminal = !h.length
        ? "No replay"
        : r.cancel
          ? "Cancelled"
          : h.at(-1)?.[2] === "TRADE"
            ? lifecycle(h, r.truncated).at(-1).name
            : "Resting";
      return `<button class="item ${selected === r ? "sel" : ""}" data-i="${i}" aria-pressed="${selected === r}">
    <span class="num">${rank(r.rank)}</span><div><b class="${side(r.side).toLowerCase()}">${side(r.side)}</b> &nbsp; <b>${fmt(r.lots)} lots</b>
    <div class="small">${html(h[0]?.[1]?.slice(0, 8))} · ${distance(r)}</div>
    <div class="mini">${terminal} · ${fmt(r.fills)} fills</div></div>
    <div class="score" title="Ranking score ${html(r.score)}">${score(r)}
      ${state ? `<div class="state">${state.action}</div>` : `<div class="meter"><i style="width:${Math.max(0, Math.min(100, r.score * 100))}%"></i></div>`}</div></button>`;
    })
    .join("");
  const list = $(".queue"),
    current = $(".sel");
  list.onclick = (e) => {
    const button = e.target.closest("[data-i]");
    if (button) {
      toolbar.textContent = "Ranked by score";
      show(visible[button.dataset.i]);
      if ($(".pane").getBoundingClientRect().top < 0)
        $(".pane").scrollIntoView({block:"start"});
    }
  };
  const y =
    current.getBoundingClientRect().top - list.getBoundingClientRect().top;
  if (y < 0 || y + current.offsetHeight > list.clientHeight)
    list.scrollTop += y - list.clientHeight / 2 + current.offsetHeight / 2;
}

function trace(title, body, count) {
  return `<section class="trace"><div class="row"><h2>${title}</h2><span class="small">${fmt(count)} events</span></div>
  <div class="scroll"><table><thead><tr><th>Local time</th><th>Sequence</th><th>Event</th><th>Price</th><th>Lots</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
}
function trades(title, list) {
  return trace(
    title,
    list
      .map(
        ([seq, t, s, p, q]) =>
          `<tr><td>${html(t)}</td><td>${html(seq)}</td><td>Resting ${side(s).toLowerCase()}</td><td>${fmt(p)}</td><td>${fmt(q)}</td></tr>`,
      )
      .join(""),
    list.length,
  );
}
const trail = [];
const drafts = new Map();
function rememberDraft() {
  const input = $("#note");
  if (selected && input) drafts.set(selected.order_id, input.value);
}
function inspect(id) {
  const source = selected;
  toolbar.textContent = "Opening related order…";
  findOrder(id, (r, books) => {
    rememberDraft();
    trail.push({row: source, books: extra});
    if (trail.length > 20) trail.shift();
    extra = books;
    show(r, true);
    $(".pane").scrollIntoView({block: "start"});
  });
}
function show(r, linked = false) {
  if (!linked) trail.length = 0;
  searchId++;
  search.value = "";
  selected = r;
  step = 0;
  before = false;
  queue();
  events = lifecycle(r.history ?? [], r.truncated);
  const d = decisions.get(r.order_id);
  $(".pane").innerHTML =
    `<section><div class="case-nav">
      ${trail.length ? '<button data-back>Back to #' + rank(trail.at(-1).row.rank) + '</button>' : ''}
      <strong>Order #${rank(r.rank)}</strong>
      <button data-jump="findings">Findings</button>
      <button data-jump="conversation">Ask about this order</button>
      <button data-jump="history">History</button>
    </div><div class="row intro"><div><h2><span class="${side(r.side).toLowerCase()}">${side(r.side)}</span> &nbsp;${fmt(r.lots)} lots at ${fmt(events[0]?.price)}</h2>
  <div class="kv"><span class="mono">${html(r.order_id)}</span> · ${duration(r)} · ${fmt(r.fills)} resting fills</div></div>
  <div class="actions">${actions.map((a) => `<button data-action="${a}" class="btn ${a === "Escalate" ? "solid" : ""} ${a === d?.action ? "chosen" : ""}">${a}</button>`).join("")}</div></div>
  <div class="note"><input id="note" aria-label="Optional review note" placeholder="Add a note to your decision (optional)" maxlength="2000" value="${html(drafts.get(r.order_id) ?? d?.note ?? "")}"></div>
  <div class="book"></div></section>`;
  if (!events.length) {
    $(".book").textContent = "Replay unavailable for this order.";
    return;
  }
  const history = events
    .map(
      (
        e,
        i,
      ) => `${i === 100 && r.truncated ? '<tr><td colspan="5">… ' + fmt(r.history_total - events.length) + " events omitted …</td></tr>" : ""}
    <tr data-step="${i}"><td><button title="Sequence ${html(e.seq)}">${html(e.time)}</button></td><td class="muted">${html(e.seq)}</td>
    <td><div class="event" style="--c:${e.event === "CANCEL" ? "#cb6442" : "#168570"}">${html(e.name)}</div></td><td>${fmt(e.price)}</td><td>${fmt(e.qty)}</td></tr>`,
    )
    .join("");
  const books = extra ? {...data.books, ...extra} : data.books;
  $(".pane").insertAdjacentHTML(
    "beforeend",
    `<div id="findings" tabindex="-1">${renderCase(r, data.session, books)}</div>
     <div id="conversation" tabindex="-1">${renderAssistant(r, data.session, books)}</div>` +
      trace("Order history", history, r.history_total ?? events.length) +
      (r.aggressor_fills?.length
        ? trades("Confirmed aggressor fills", r.aggressor_fills)
        : "") +
      (r.nearby?.length
        ? trades("Other orders’ trades · ±8 messages from last event", r.nearby)
        : ""),
  );
  bindCase($("#findings"), r, data.session, books, inspect);
  bindAssistant($("#conversation"), r, data.session, books, inspect, caseFacts);
  renderBook();
}
function renderBook(remove = false) {
  const e = events[step],
    seq = e.seq - (before ? 1 : 0);
  const book = data.books?.[seq] ?? extra?.[seq];
  const current = before
    ? step === 100 && selected.truncated
      ? null
      : events[step - 1]
    : e;
  const view = snapshot(book ?? [], selected.side, current, remove);
  const why = !book
    ? "Snapshot unavailable"
    : !current || current.lots === 0
      ? "No resting order"
      : current.lots == null
        ? "Remainder unknown"
        : "Outside visible depth";
  const width = $(".book").clientWidth - (innerWidth <= 940 ? 32 : 52);
  $(".book").innerHTML =
    `<div class="row"><h2>Order book <span class="small" style="font-weight:400;letter-spacing:0">&nbsp; / &nbsp; Lots by price</span></h2>
    <div class="legend"><span class="key" style="--c:#49a897">Bid</span><span class="key" style="--c:#f19878">Ask</span><span class="key" style="--c:#c9462b">Selected level</span></div></div>
    ${book ? depth(view, current, width, remove) : '<p class="message">Replay unavailable for this sequence.</p>'}
    <div class="row"><div class="tabs"><button class="tab ${before ? "active" : ""}" data-before>${step === 0 ? "Before" : "Before " + html(e.event.toLowerCase())}</button>
    ${events.map((a, i) => (a.event === "CANCEL" && events[i + 1]?.event === "PLACE" && step !== i ? "" : `<button class="tab ${step === i && !before ? "active" : ""}" data-step="${i}">${html(a.name)}</button>`)).join("")}</div><span class="mono muted">Seq ${html(seq)}</span></div>
    <div class="row controls"><label><input type="checkbox" id="remove" ${view.index < 0 ? "disabled" : ""} ${remove ? "checked" : ""}>Subtract order · ${view.index < 0 ? why : fmt(Math.round(view.share * 1000) / 10) + "% of level"}</label>
    ${book ? '<button class="tiny" id="table" aria-expanded="false">Depth table</button>' : ""}</div>
    ${remove ? '<p class="small">Only this level changes. Market reactions are unknown.</p>' : ""}
    <div class="scroll" id="ladder" hidden><table><thead><tr><th>Side</th><th>Price</th><th>Lots</th></tr></thead><tbody>${view.levels.map(([p, q], i) => `<tr><td>${side(i < 10 ? 1 : -1)}</td><td>${fmt(p)}</td><td>${fmt(q)}</td></tr>`).join("")}</tbody></table></div>`;
  $("#remove").onchange = (e) => renderBook(e.target.checked);
  if ($("#table"))
    $("#table").onclick = () => {
      $("#ladder").hidden = !$("#ladder").hidden;
      $("#table").setAttribute("aria-expanded", String(!$("#ladder").hidden));
    };
  document
    .querySelectorAll(".trace [data-step]")
    .forEach((tr) =>
      tr.classList.toggle(
        "active",
        !before && Number(tr.dataset.step) === step,
      ),
    );
}
$(".pane").onclick = (e) => {
  const jump = e.target.closest(".case-nav [data-jump]");
  if (jump) {
    const target = jump.dataset.jump === "history" ? $(".trace") : $("#" + jump.dataset.jump);
    target.tabIndex = -1;
    target.focus({preventScroll:true});
    target.scrollIntoView({block:"start"});
    return;
  }
  if (e.target.closest(".case-nav [data-back]")) {
    rememberDraft();
    const prev = trail.pop();
    extra = prev.books;
    toolbar.textContent = "Returned to #" + rank(prev.row.rank);
    show(prev.row, true);
    $(".pane").scrollIntoView({block:"start"});
    return;
  }
  const el = e.target.closest(".intro [data-action],.book [data-step],.trace [data-step],.book [data-before]");
  if (!el) return;
  if (el.dataset.action) return decide(el.dataset.action);
  before = el.hasAttribute("data-before");
  if (!before) step = Number(el.dataset.step);
  renderBook();
};
budget.onchange = () => show(rows().includes(selected) ? selected : rows()[0]);
$(".search").onsubmit = async (e) => {
  e.preventDefault();
  findOrder(search.value.trim(), (r, books) => {
    extra = books;
    show(r);
  });
};
async function findOrder(id, open) {
  const ticket = ++searchId;
  const match = data.orders.find((r) => r.order_id === id);
  if (match) {
    toolbar.textContent = "Found #" + rank(match.rank);
    return open(match, null);
  }
  toolbar.textContent = "Finding order…";
  try {
    const result = await get(
      url(data.session.file_id) + "/orders/" + encodeURIComponent(id),
    );
    if (ticket !== searchId) return;
    read(result.order);
    toolbar.textContent = "Found #" + rank(result.order.rank);
    open(result.order, result.books);
  } catch (err) {
    if (ticket === searchId) toolbar.textContent = err.message;
  }
};
search.oninput = () => {
  searchId++;
  toolbar.textContent = search.value
    ? "Press Enter to search"
    : "Ranked by score";
};
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !$("#review").hidden && !e.target.closest("input,textarea,[contenteditable]")) {
    e.preventDefault();
    search.focus();
  }
  if (e.key === "Escape") $("#sessions").open = false;
});
function validate() {
  const panel = $("#validation");
  const pair = data.pair?.map((rank) =>
    data.orders.find((r) => r.rank === rank),
  );
  if (pair?.length !== 2 || !pair.every(Boolean)) {
    panel.innerHTML =
      '<section class="message">No close comparison exists for this session.</section>';
    return;
  }
  const curves = pair.map((r) => lifecycle(r.history, r.truncated));
  const axes = {
    size: Math.max(1, ...curves.flat().map((e) => e.lots)),
    time: Math.max(1, ...curves.flat().map((e) => e.ms)),
  };
  const metric = (k, v) =>
    `<div class="row metric"><span>${k}</span><b>${v}</b></div>`;
  const cards = pair
    .map((r, i) => {
      const letter = i ? "B" : "A",
        spoof = answer?.spoof === letter,
        curve = curves[i];
      const replace = curve.slice(1).find((e) => e.event === "PLACE");
      return `<section><div class="row vhead"><h2>Order ${letter} ${answer ? '<span class="muted">#' + rank(r.rank) + "</span>" : ""}</h2>
      ${answer ? `<div class="truth ${spoof ? "bad" : "good"}">${spoof ? "Spoof" : "Genuine"}</div>` : ""}</div>
      <div class="chartbox"><div class="row small"><span>Resting size · lots</span><span>Elapsed time · ms</span></div>
      ${r.truncated ? "History incomplete" : comparison(curve, axes, !answer ? "#405758" : spoof ? "#bb4b29" : "#167c6a")}</div>
      <div class="compare">${answer ? metric("Model score", score(r)) : ""}
      ${metric("Initial " + side(r.side).toLowerCase(), fmt(r.lots) + " lots at " + fmt(curve[0]?.price))}
      ${metric("Distance from best", distance(r))}
      ${metric("Time to replacement", replace ? fmt(replace.ms) + " ms" : "—")}
      ${metric("Elapsed time", duration(r))}
      ${metric("Same-side withdrawals ±8 messages", fmt(peers(r, "same")))}
      ${metric("Resting fills", fmt(r.fills))}</div></section>`;
    })
    .join("");
  const m = answer?.metrics ?? {};
  const winner = pair[answer?.spoof === "A" ? 0 : 1],
    other = pair.find((r) => r !== winner);
  panel.innerHTML = `<section class="row vs"><div>
    <h2>${answer ? (answer.choice === answer.spoof ? "Correct. " : "") + "Order " + answer.spoof + " was the spoof" : "Which order was the spoof?"}</h2>
    <p class="small">${answer ? "You chose " + answer.choice + ". The simulator labelled order " + (answer.spoof === "A" ? "B" : "A") + " genuine." : "Compare the two histories, then choose an order to reveal both labels and ranks."}</p>
    </div><div class="actions">${answer ? '<button class="btn" data-hide>Hide labels</button>' : '<button class="btn" data-answer="A">Order A</button><button class="btn" data-answer="B">Order B</button>'}</div></section>
    <div class="pair">${cards}</div>
    ${
      answer
        ? `<section class="conclusion"><div class="row"><div><h2>${winner.score === other.score ? "The scores tied" : other.rank < winner.rank ? "The genuine order ranked higher" : "The spoof ranked higher"}</h2>
      <p>${other.rank <= 20 ? "The genuine order was a false alert in the top 20. " : ""}Session AP ${m.ap?.toFixed(3) ?? "—"} · Precision at 20 ${m.precision20?.toFixed(3) ?? "—"} · Recall at 20 ${m.recall20?.toFixed(3) ?? "—"} · False alerts ${fmt(m.false_alerts)} · Episodes found ${fmt(m.episodes20)}</p></div>
      <a href="#review" class="btn">Return to queue</a></div></section>`
        : ""
    }`;
}
document.addEventListener("click", (e) => {
  if (!e.target.closest("#sessions")) $("#sessions").open = false;
});
$("#validation").onclick = async (e) => {
  if (e.target.hasAttribute("data-hide")) {
    answer = null;
    validate();
    return;
  }
  const choice = e.target.dataset.answer;
  if (!choice) return;
  const ticket = ++revealId;
  $(".vs .actions").innerHTML = "Revealing…";
  try {
    const result = await get(url(data.session.file_id) + "/reveal");
    if (ticket !== revealId) return;
    answer = { choice, ...result };
    validate();
  } catch (err) {
    if (ticket === revealId) {
      validate();
      $(".vs .small").textContent = err.message + " Try again.";
    }
  }
};
function route() {
  revealId++;
  searchId++;
  answer = null;
  if (!data) return;
  const review = reviewing();
  $("#review").hidden = !review;
  $("#validation").hidden = review;
  $("#validation").replaceChildren();
  $('nav a[href="#validation"]').hidden = !data.session.validation;
  $('nav a[href="#validation"]').classList.toggle("on", !review);
  $('nav a[href="#review"]').classList.toggle("on", review);
  $("h1").textContent = review ? "Order review" : "Matched orders";
  if (review) {
    show(selected);
  } else validate();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
window.addEventListener("resize", () => {
  if (!data) return;
  if (!reviewing()) validate();
  else if (events?.length) renderBook($("#remove")?.checked);
});
function failure(error, retry) {
  const button = document.createElement("button");
  button.className = "tiny";
  button.textContent = "Retry";
  button.onclick = retry;
  $("#status").replaceChildren(error.message + " ", button);
}
async function load(session) {
  const ticket = ++loadId;
  searchId++;
  revealId++;
  data = null;
  extra = null;
  decisions.clear();
  drafts.clear();
  trail.length = 0;
  undo.length = 0;
  $("#sessions").open = false;
  $("#sessions summary").textContent = label(session);
  $("#sessions summary").setAttribute("aria-label", "Choose session, " + label(session));
  for (const b of $("#options").children)
    b.setAttribute("aria-pressed", String(b.value === session.file_id));
  $("#review").hidden =
    $("#validation").hidden =
    $("#export").hidden =
      true;
  $('nav a[href="#validation"]').hidden = !session.validation;
  $("#total").textContent = "";
  $("#status").textContent = "Loading ranked orders…";
  try {
    const result = await get(url(session.file_id));
    if (ticket !== loadId) return;
    if (!result.orders?.length)
      throw new Error("No ranked orders in this session.");
    data = result;
    // The catalog marks held-out sessions even when no suitable pair was found.
    data.session.validation = session.validation;
    $("#total").textContent = fmt(result.session.n_orders) + " orders";
    $("#status").textContent = "";
    data.orders.forEach(read);
    selected = rows()[2] ?? rows()[0];
    const exp = $("#export");
    exp.disabled = false;
    exp.textContent = "Export CSV";
    exp.onclick = async () => {
      exp.disabled = true;
      exp.textContent = "Exporting…";
      try { await exportCSV(session.file_id); }
      catch { if(ticket===loadId) toolbar.textContent = "Export failed. Please retry."; }
      finally { if(ticket===loadId){ exp.disabled=false; exp.textContent="Export CSV"; } }
    };
    $("#export").hidden = false;
    toolbar.textContent = "Decisions saved locally";
    route();
  } catch (err) {
    if (ticket === loadId) failure(err, () => load(session));
  }
}
async function start() {
  try {
    const { sessions, default_file_id } = await get("/api/sessions");
    if (!sessions.length) throw new Error("No sessions available.");
    $("#tools").hidden = false;
    const groups = new Map();
    for (const session of sessions) {
      const name = label(session);
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(session);
    }
    $("#options").replaceChildren(
      ...Array.from(groups).flatMap(([name, runs]) => runs.map((s, index) => {
        const b = document.createElement("button");
        b.value = s.file_id;
        b.textContent = name;
        if (runs.length > 1) {
          const run = document.createElement("span");
          run.textContent = "Run " + (index + 1);
          b.append(" ", run);
        }
        b.onclick = () => load(s);
        return b;
      })),
    );
    load(sessions.find((s) => s.file_id === default_file_id) ?? sessions[0]);
  } catch (err) {
    failure(err, start);
  }
}
start();
