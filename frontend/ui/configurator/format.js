// Numbers as the page shows them.

export const gb = b => b == null ? "?" : b > 0 && b < 1e8 ? Math.max(1, Math.round(b / 1e6)) + " MB" : (b / 1e9).toFixed(1) + " GB";
export const gib = b => b == null ? "?" : (b / 2 ** 30).toFixed(0) + " GiB";
export const gibUp = b => b == null ? "?" : Math.ceil(b / 2 ** 30) + " GiB";  // (what is needed)
export const tokens = n => n == null ? "?" : n >= 1048576 ? n / 1048576 + "M" : n >= 1024 ? Math.round(n / 1024) + "K" : String(n);
export const grouped = n => n == null ? "?" : Number(n).toLocaleString("en-US");
export const duration = s => s == null ? "" : s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h";
export const rate = r => r == null ? "" : (r / 1e6).toFixed(1) + " MB/s";

// An error from a script (plan.py, download_weights.py) in one line: the last line of a Python traceback.
export function oneLine(text) {
  const lines = String(text ?? "").trim().split("\n").map(l => l.trim()).filter(Boolean);
  if (!lines.length) return "";
  return lines[0].startsWith("Traceback") ? lines[lines.length - 1] : lines[0];
}
