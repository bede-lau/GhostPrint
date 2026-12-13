export async function get(path) {
  const res = await fetch(path);
  const payload = await res.json();
  if (!res.ok) throw new Error(payload.error || "Data unavailable");
  return payload;
}

export async function exportCSV(id) {
  const link = document.createElement("a");
  link.href = "/api/sessions/" + encodeURIComponent(id) + "/predictions.csv";
  link.download = "predictions.csv";
  link.click();
}
