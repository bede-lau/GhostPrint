import { fmt, html, side } from "./model.js";

const text = (x, y, t, anchor = "middle", fill = "#526363") =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${fill}">${html(t)}</text>`;
const start = (w, h, label) =>
  `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}" font-family="Menlo,monospace" font-size="12">`;
const compact = (n) =>
  n >= 1000
    ? fmt(Math.round(n / 10) / 100) + "k"
    : fmt(Math.round(n * 100) / 100);
function grid(l, r, y, max, steps) {
  let s = "";
  for (let i = 0; i <= steps; i++) {
    const value = (max * i) / steps;
    s +=
      `<path d="M${l} ${y(value)}H${r}" stroke="#e0e6e3"/>` +
      text(l - 7, y(value) + 4, compact(value), "end");
  }
  return s;
}

export function depth({ levels, index }, event, width, removed) {
  const w = Math.max(300, Math.round(width)),
    b = w < 600 ? 196 : 207,
    dx = (w - 60) / 20;
  const peak = Math.max(1, ...levels.map(([, q]) => q ?? 0));
  const step = 10 ** Math.floor(Math.log10(peak));
  const max = (Math.ceil(peak / (step / 2)) * step) / 2;
  const y = (q) => b - ((b - (index < 0 ? 15 : 46)) * q) / max,
    x = (i) => 48 + dx * (i + 0.5);
  let s =
    start(w, b + 26, "Bid and ask depth by price in lots") +
    grid(48, w - 12, y, max, 5);
  s += `<path d="M${x(9.5)} ${y(max)}V${b}" stroke="#68807c" stroke-dasharray="4 4"/>`;
  const skip = Math.ceil(
    (Math.max(4, ...levels.map(([p]) => String(p).length)) * 7.5 + 3) / dx,
  );
  levels.forEach(([p, q], i) => {
    if (!Number.isFinite(p) || !Number.isFinite(q)) return;
    const c = i === index ? "#c9462b" : i < 10 ? "#49a897" : "#f19878";
    s += `<rect x="${x(i) - dx * 0.38}" y="${y(q)}" width="${dx * 0.76}" height="${b - y(q)}" rx="2" fill="${c}"><title>${side(i < 10 ? 1 : -1)} ${fmt(p)} · ${fmt(q)} lots</title></rect>`;
    if (
      i === index ||
      (i % skip === 0 && (index < 0 || Math.abs(index - i) >= skip))
    )
      s += text(x(i), b + 19, p, "middle", i === index ? "#ad3a21" : "#526363");
  });
  if (index >= 0) {
    const label = removed
      ? `${fmt(levels[index][1])} lots left`
      : `${fmt(event.lots)} of ${fmt(levels[index][1])} lots`;
    const half = label.length * 3.7 + 13,
      center = Math.min(w - half, Math.max(half, x(index)));
    s +=
      `<path d="M${x(index)} 33V${y(levels[index][1])}" stroke="#ac432d" stroke-dasharray="4 3"/><rect x="${center - half}" y="3" width="${2 * half}" height="30" rx="5" fill="#19292c"/>` +
      text(center, 23, label, "middle", "white");
  }
  return s + "</svg>";
}

export function comparison(events, axes, color) {
  if (events.some((e) => e.lots == null))
    return "<p>Resting size unavailable.</p>";
  const w = innerWidth < 700 ? 350 : 560,
    b = w === 350 ? 147 : 187;
  const x = (t) => 48 + ((w - 78) * t) / axes.time,
    y = (q) => b - ((b - 38) * q) / axes.size;
  const peak = events.reduce((a, e) => (e.lots > a.lots ? e : a)),
    end = events.at(-1);
  let s =
    start(w, b + 30, "Resting size in lots by elapsed time in milliseconds") +
    grid(48, w - 30, y, axes.size, 3);
  for (let i = 0; i <= 3; i++)
    s += text(x((axes.time * i) / 3), b + 20, compact((axes.time * i) / 3));
  const path =
    "M48 " +
    b +
    events
      .filter((e, i) => events[i + 1]?.ms !== e.ms)
      .map((e) => `H${x(e.ms)}V${y(e.lots)}`)
      .join("");
  s += `<path d="${path}V${b}Z" fill="${color}" fill-opacity=".10"/><path d="${path}" fill="none" stroke="${color}" stroke-width="2.6"/>`;
  for (const point of [peak, end])
    s += `<circle cx="${x(point.ms)}" cy="${y(point.lots)}" r="4" fill="${color}"/>`;
  s += text(
    Math.min(w - 90, x(peak.ms)),
    y(peak.lots) - 12,
    fmt(peak.lots) + " lots",
    "start",
    color,
  );
  s += text(
    Math.max(105, x(end.ms) - 6),
    b - 12,
    fmt(end.ms) + " ms",
    "end",
    color,
  );
  return s + "</svg>";
}
