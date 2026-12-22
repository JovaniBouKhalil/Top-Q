/* Start page: a working example. Every question shown is a saved output of the real models. */
import { $, api, attrs, highlight, reveal, row } from "./ui.js";

let examples = [];

/** Show one example: its text with highlighted sentences, and its questions with the second one open. */
function show(ex) {
  const l = attrs(ex.result.language), box = $("passage");
  const rows = ex.result.questions.map((q, i) => Object.assign(row(q, i, l), { q, i, open: false }));
  const set = (x, open) => {
    rows.forEach((o) => { if (o !== x && o.open) { o.open = false; o.set(false); } });      // one question at a time
    x.open = open; x.set(open); if (open) reveal(box, x);
  };
  rows.forEach((x, i) => {
    x.set(false); x.toggle = () => set(x, !x.open);
    x.button.addEventListener("click", x.toggle);
    x.button.addEventListener("keydown", (e) => { const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (d && rows[i + d]) { e.preventDefault(); rows[i + d].button.focus(); } });
  });
  $("questions").replaceChildren(...rows.map((x) => x.node));
  highlight(box, ex.text, rows, l);
  set(rows[1], true);
  document.querySelectorAll("[data-lang]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.lang === ex.result.language));
}

document.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", () => { const ex = examples.find((e) => e.result.language === b.dataset.lang); if (ex) show(ex); }));

api("examples").then((all) => {
  examples = all.sort((a, b) => a.text.length - b.text.length);                              // the short English chapter first
  show(examples.find((e) => e.result.language === "en"));
  document.body.classList.add("lit");
}).catch(() => { $("example-msg").textContent = "The example could not load. You can still create questions."; });
