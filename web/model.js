export const fmt = (n) =>
  Number.isFinite(n)
    ? n.toLocaleString("en-GB", { maximumFractionDigits: 8 })
    : "—";
export const rank = (n) => String(n).padStart(2, "0");
export const side = (sign) =>
  sign === 1 ? "Bid" : sign === -1 ? "Ask" : "Unknown";
export const html = (value) =>
  String(value ?? "—").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
export const key = (session, id) =>
  "ghostprint:" + JSON.stringify([session.model, session.file_id, id]);

export function nextOrder(rows, id, decisions) {
  const start = rows.findIndex((r) => r.order_id === id);
  for (let offset = 1; offset <= rows.length; offset++) {
    const row = rows[(start + offset) % rows.length];
    if (!decisions.has(row.order_id)) return row;
  }
}
export function peers(row, side) {
  const a = row["peer_" + side + "_count_before_8"],
    b = row["peer_" + side + "_count_after_8"];
  return Number.isFinite(a) && Number.isFinite(b) ? a + b : null;
}

function millis(t) {
  const [hours, minutes, seconds] = t.split(":").map(Number);
  return ((hours * 60 + minutes) * 60 + seconds) * 1000;
}

export function lifecycle(history, truncated = false) {
  let price = null,
    lots = null;
  return history.map(([seq, time, event, p, q], i) => {
    if (truncated && i === 100) {
      price = null;
      lots = null;
    }
    let name = event;
    if (event === "PLACE") {
      name = !i
        ? "Placed"
        : price !== p
          ? "Repriced"
          : q !== history[i - 1][4]
            ? "Resized"
            : "Replaced";
      price = p;
      lots = q;
    } else if (event === "CANCEL") {
      name = "Cancelled";
      lots = 0;
    } else if (event === "TRADE") {
      lots = lots != null && q != null && q <= lots ? lots - q : null;
      name = lots === 0 ? "Filled" : lots > 0 ? "Partial fill" : "Fill";
    } else {
      if (event === "AMEND") {
        price = p ?? price;
        lots = q;
        name = "Amended";
      } else lots = null;
    }
    return {
      seq,
      time,
      event,
      name,
      price: p,
      qty: q,
      lots,
      level: price,
      ms: Math.round((millis(time) - millis(history[0][1])) * 1000) / 1000,
    };
  });
}

// The API orders bids from far to near and asks from near to far.
export function snapshot(book, side, event, remove = false) {
  const visible = event?.lots > 0 && Number.isFinite(event.level);
  const index = visible
    ? book.findIndex(
        ([price, qty], i) =>
          price === event.level &&
          qty >= event.lots &&
          (i < 10 ? 1 : -1) === side,
      )
    : -1;
  const levels = book.map(([p, q], i) => [
    p,
    remove && i === index ? q - event.lots : q,
  ]);
  return {
    levels,
    index,
    share: index < 0 ? null : event.lots / book[index][1],
  };
}
