import { fmt, html, lifecycle, rank, side, snapshot } from "./model.js";

const number = (r) => "#" + rank(r.rank);
const score = (r) =>
  Number.isFinite(r.score) ? r.score.toFixed(4) : "unavailable";
const byRole = (r, role) =>
  (r.investigation?.related ?? []).filter((x) => x.role === role);
const evidenceLimit =
  "Ownership is unknown. This feed cannot establish intent.";

// This review policy never records a decision or changes a model score.
export function recommendation(r) {
  const repeated = byRole(r, "repeat")[0];
  const opposite = byRole(r, "opposite")[0];
  if (r.truncated || !r.history?.length || !r.investigation?.baseline?.count)
    return {
      action: "Defer",
      reason: "Check the missing history or comparison data before deciding.",
    };
  if (
    r.cancel &&
    r.fills === 0 &&
    !r.aggressor_fills?.length &&
    r.placements > 1 &&
    repeated &&
    opposite
  )
    return {
      action: "Escalate",
      reason: `Review the repeated placements on ${number(repeated)} alongside the opposite-side fills on ${number(opposite)}.`,
    };
  if (
    !r.cancel &&
    r.placements === 1 &&
    r.fills > 0 &&
    lifecycle(r.history).at(-1)?.name === "Filled"
  )
    return {
      action: "Dismiss",
      reason: "The order filled in full after a single placement.",
    };
  if (repeated)
    return {
      action: "Defer",
      reason: `Compare the withdrawals on ${number(repeated)} for a wider market move.`,
    };
  if (opposite)
    return {
      action: "Defer",
      reason: `Check the trade timing on ${number(opposite)} before linking the two orders.`,
    };
  return {
    action: "Defer",
    reason: "Compare nearby orders for a repeated pattern before escalating.",
  };
}

function depth({ r, books }) {
  const first = lifecycle(r.history ?? [])[0];
  const book = books?.[first?.seq];
  const { index, share } = snapshot(book ?? [], r.side, first);
  if (index < 0) return "The initial quantity at that price is unavailable.";
  const total = book[index][1];
  return `At sequence ${first.seq}, this order supplied ${fmt(first.qty)} of ${fmt(total)} lots at ${fmt(first.price)} (${(100 * share).toFixed(1)}%). Subtracting it leaves ${fmt(total - first.qty)} lots at that price.`;
}

function summary({ r }) {
  return `${number(r)} · ${side(r.side)} for ${fmt(r.lots)} lots. ${fmt(r.placements)} ${r.placements === 1 ? "placement" : "placements"}, ${fmt(r.fills)} resting ${r.fills === 1 ? "fill" : "fills"}. ${r.cancel ? "Cancelled after" : "Observed for"} ${fmt(r.elapsed / 1e6)} ms. Exchange sequences ${r.start}–${r.end}.`;
}

function ranking({ r, session, facts }) {
  return `Rank ${fmt(r.rank)} of ${fmt(session.n_orders)} by score (${score(r)}). ${facts.sensitivity || "A model sensitivity check is unavailable."} The score sets review priority and cannot prove intent.`;
}

function challenge({ facts }) {
  return facts.counters.some((x) => x.includes("intent"))
    ? facts.counters.join(" ")
    : [...facts.counters, evidenceLimit].join(" ");
}

function compare({ r }) {
  const b = r.investigation?.baseline;
  if (!b?.count) return "A comparison group is unavailable for this order.";
  return `${fmt(b.multi_count)} of ${fmt(b.count)} ${side(r.side).toLowerCase()}s had multiple placements. Median size was ${fmt(b.median_lots)} lots against ${fmt(r.lots)} here. Median observed duration was ${fmt(b.median_ms)} ms against ${fmt(r.elapsed / 1e6)} ms here.`;
}

function elsewhere({r, session}) {
  const w = r.investigation?.window;
  if (!w || !Array.isArray(session.repeats)) return related({r}, "repeat");
  const matches = session.repeats.filter(x =>
    x.side === r.side && (x.start < w.start || x.start > w.end) &&
    Math.max(x.lots, r.lots) <= 2 * Math.min(x.lots, r.lots));
  const links = matches.slice(0, 2).map(x => ({...x, role: "elsewhere", fills: 0}));
  const subject = side(r.side).toLowerCase() + "s";
  return {
    text: `Outside this window, ${fmt(matches.length)} ${subject} within half to twice this size had multiple placements and were cancelled without a resting fill. ${links.map(describe).join(" ")}`,
    links,
  };
}

function describe(x) {
  if (x.role === "elsewhere") return `${number(x)} · ${x.time}, ${fmt(x.lots)} lots (sequence ${x.start}).`;
  return `${number(x)} · ${side(x.side)} for ${fmt(x.lots)} lots, ${x.role === "repeat" ? "replaced then withdrawn without a resting fill" : "placed during the pattern and traded"}. Sequences ${x.start}–${x.end}.`;
}

function related({ r }, role) {
  if (!r.investigation?.window || !r.cancel || r.fills !== 0)
    return {
      text: "No pattern search is available for this order. " + evidenceLimit,
    };
  const links = role ? byRole(r, role) : (r.investigation.related ?? []);
  const { start, end } = r.investigation.window;
  const qualifier =
    role === "opposite" && links.length
      ? "Possible matches only. A price benefit cannot be verified. "
      : "";
  const observation = links.length
    ? links.map(describe).join(" ")
    : `No matching ${role === "opposite" ? "opposite-side trades" : role === "repeat" ? "repeat placements" : "orders"} found.`;
  return {
    text: `Placement search · sequences ${start}–${end}. ${qualifier}${observation} ${evidenceLimit}`,
    links,
  };
}

function details(order) {
  const trades = (order.history ?? []).filter((e) => e[2] === "TRADE");
  const first = trades[0];
  const fill = first
    ? `Recorded trade · ${first[1]} at ${fmt(first[3])} for ${fmt(first[4])} lots (sequence ${first[0]}).`
    : order.fills === 0
      ? "No resting fills."
      : "Trade details unavailable.";
  return {
    text: `${describe(order)} ${fill} ${evidenceLimit}`,
    links: [order],
  };
}

// Each handler reads a single case and returns text or a response with inspectable orders.
const topics = [
  [
    "checks",
    /counter|weak|against|innocent|alternative|normal explanation|contradict|false (positive|alert)|doubt/,
    challenge,
  ],
  [
    "next",
    /next|recommend|escalat|dismiss|defer|do now|what should|action/,
    ({ r }) => {
      const { action, reason } = recommendation(r);
      return {
        text: `Suggested action · ${action}. ${reason}`,
        links: r.investigation?.related,
      };
    },
  ],
  [
    "opposite",
    /benefi|opposite|profit|other side|helped/,
    (c) => related(c, "opposite"),
  ],
  [
    "elsewhere",
    /elsewhere|other times|another time|rest of (the )?day|earlier today|across (the )?session|similar pattern|pattern.*today/,
    elsewhere,
  ],
  [
    "related",
    /related|linked|episode|connect|other orders|nearby|similar order/,
    (c) => related(c),
  ],
  [
    "repeat",
    /repeat|similar pattern|again|elsewhere|pattern/,
    (c) => related(c, "repeat"),
  ],
  [
    "depth",
    /depth|book|volume|impact|liquidity|subtract|share of|level/,
    depth,
  ],
  [
    "compare",
    /compare|typical|unusual|median|rare|often|common|normal|big|large|size|fast|average|outlier|statistic/,
    compare,
  ],
  [
    "rank",
    /rank|score|model|sensitivity|confidence|probability|what if|algorithm/,
    ranking,
  ],
  [
    "summary",
    /summary|summari[sz]|how long|what happened|duration|fills?|traded|time|cancel|sequence|history/,
    summary,
  ],
  [
    "why",
    /why|evidence|suspicious|investigate|flagged|alert|replac|repric/,
    (c) =>
      [...c.facts.reasons, c.facts.sensitivity].filter(Boolean).join(" ") ||
      summary(c),
  ],
  [
    "limits",
    /owner|who|intent|spoof|manipulat|genuine|proof|same trader/,
    () => evidenceLimit,
  ],
];

const followUp = {
  rank: "compare",
  why: "checks",
  compare: "repeat",
  repeat: "opposite",
  elsewhere: "checks",
  opposite: "related",
  related: "checks",
  checks: "next",
  summary: "depth",
  depth: "compare",
  next: "why",
  limits: "checks",
};

export function conversation(context, handlers = topics) {
  let previous, subject;
  return (question) => {
    const query = question.trim().toLowerCase();
    const ref = query.match(/#([0-9,]+)/)?.[1].replaceAll(",", "");
    if (ref && Number(ref) !== context.r.rank) {
      subject = context.r.investigation?.related?.find(
        (x) => x.rank === Number(ref),
      );
      if (!subject) subject = elsewhere(context).links?.find(x => x.role === "elsewhere" && x.rank === Number(ref));
      previous = "related";
      return subject
        ? details(subject)
        : {
            text: "That rank is outside this case. Open it in the queue or search by exact order ID.",
          };
    }
    if (
      !ref &&
      subject &&
      /when|did it trade|its fills|about (it|that)|more about/.test(query)
    )
      return details(subject);
    const match =
      /^(and )?(why|tell me more|more|go on|what else|how so|explain|show me)[?!. ]*$/.test(
        query,
      ) && previous
        ? handlers.find(([topic]) => topic === followUp[previous])
        : handlers.find(([, pattern]) => pattern.test(query));
    if (!match)
      return {
        text: "I can check this order’s score, history, visible size, related trades or counterevidence.",
      };
    const [topic, , answer] = match;
    previous = topic;
    const result = answer(context);
    subject = result.links?.length === 1 ? result.links[0] : undefined;
    return typeof result === "string" ? { text: result } : result;
  };
}

export function report(context, note = "", decision = "") {
  const { r, session, facts } = context;
  const { action, reason } = recommendation(r);
  const relatedOrders = r.investigation?.related ?? [];
  const w = r.investigation?.window;
  const events = [r, ...relatedOrders]
    .flatMap((x) => {
      const history = x.history ?? [];
      return history.map(([seq, time, type, p, q]) => ({
        seq,
        line: `${seq}   ${time}   ${number(x)}   ${type}   ${fmt(q)} lots at ${fmt(p)}`,
      }));
    })
    .sort((a, b) => a.seq - b.seq);
  return [
    `Ghostprint · Case ${number(r)}`,
    [
      session.symbol,
      session.exchange,
      session.date,
      session.file_id,
      session.model,
    ]
      .filter(Boolean)
      .join(" · "),
    `Order ID ${r.order_id}`,
    summary(context),
    "",
    `Suggested action · ${action}`,
    reason,
    `Analyst decision · ${decision || "Pending"}`,
    ...(note.trim() ? [`Analyst note at export · ${note.trim()}`] : []),
    "",
    "Evidence",
    ...facts.reasons.map((s) => "• " + s),
    depth(context),
    ranking(context),
    "",
    "Counterevidence",
    challenge(context),
    "",
    "Possible links",
    ...(w && r.cancel && r.fills === 0
      ? [`Initial placements searched in sequences ${w.start}–${w.end}.`]
      : []),
    ...(relatedOrders.length
      ? relatedOrders.map((x) => describe(x) + " ID " + x.order_id)
      : ["No candidate orders supplied."]),
    "",
    ...(r.cancel && !r.fills && r.placements > 1 && session.repeats
      ? ["Session comparison", elsewhere(context).text, ""] : []),
    "Exchange events · local time",
    ...[r, ...relatedOrders]
      .filter((x) => x.history_total > x.history?.length)
      .map(
        (x) =>
          `${number(x)} · ${fmt(x.history_total - x.history.length)} events omitted.`,
      ),
    ...events.map((x) => x.line),
    "",
  ].join("\n");
}

export function renderAssistant(r) {
  const prompts = [
    "Why this rank?",
    r.cancel && !r.fills ? "Who might benefit?" : "How unusual is this?",
    "What weakens the case?",
    ...(r.cancel && !r.fills && r.placements > 1 ? ["Similar patterns today?"] : []),
  ];
  return `<section class="case-assistant" aria-label="Investigation assistant">
    <div class="row"><h2>Ask Ghostprint</h2><button class="tiny" type="button" data-report>Download case report</button></div>
    <div class="dialogue" role="log" aria-label="Case conversation"></div>
    <div class="prompts">${prompts.map((q) => `<button type="button">${q}</button>`).join("")}</div>
    <form><input aria-label="Question about this order" placeholder="Ask about order ${html(number(r))}…" maxlength="300" required autocomplete="off"><button type="submit" class="btn solid">Ask</button></form>
  </section>`;
}

export function bindAssistant(root, r, session, books, inspect, caseFacts) {
  const context = { r, session, books, facts: caseFacts(r, session, books) };
  const ask = conversation(context);
  const panel = root.querySelector(".case-assistant");
  const log = panel.querySelector(".dialogue");
  const field = panel.querySelector("input");
  const submit = (question) => {
    if (!question.trim()) return;
    const { text, links = [] } = ask(question);
    const turn = document.createElement("div");
    turn.className = "turn";
    turn.innerHTML = `<b>${html(question)}</b><p>${html(text)}</p>`;
    for (const order of links) {
      const button = document.createElement("button");
      button.className = "tiny";
      button.textContent = "Inspect " + number(order);
      button.onclick = () => inspect(order.order_id);
      turn.append(button);
    }
    if (log.childElementCount >= 10) log.firstElementChild.remove();
    log.append(turn);
    log.scrollTop = log.scrollHeight;
    field.focus({ preventScroll: true });
  };
  panel.querySelector("form").onsubmit = (e) => {
    e.preventDefault();
    submit(field.value.trim());
    field.value = "";
  };
  for (const prompt of panel.querySelectorAll(".prompts button"))
    prompt.onclick = () => submit(prompt.textContent);
  panel.querySelector("[data-report]").onclick = () => {
    const pane = root.closest(".pane") ?? root;
    const note = pane.querySelector("#note")?.value ?? "";
    const decision = pane.querySelector(".actions .chosen")?.dataset.action;
    const blob = new Blob([report(context, note, decision)], {
      type: "text/plain;charset=utf-8",
    });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `Ghostprint-${session.file_id}-${r.order_id}.txt`.replace(
      /[^\w.-]/g,
      "_",
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  };
}
