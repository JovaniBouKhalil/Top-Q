/* The look of the tool. Read: the text and its questions side by side. Practise: the same questions as cards. */
import { $, attrs, calm, el, highlight, reveal, row, source, verdict } from "./ui.js";
import { start } from "./tool.js";

const passage = $("passage");

/** A card with the question in front and the answer on the back. */
function card(q, i, l) {
  const s = (c, ...x) => el("span", { class: c }, ...x);
  const front = s("face front", s("cnum", String(i + 1)), s("ctxt", q.question));
  const back = s("face back", s("cnum", String(i + 1)), s("ca", q.answer), s("csrc", ...source(q)), verdict(q, "cver"));
  const button = el("button", { type: "button", class: "flip" }, front, back), node = el("li", { class: "card", ...l }, button);
  return { node, button, set: (o) => { node.classList.toggle("flipped", o); button.setAttribute("aria-pressed", o); front.setAttribute("aria-hidden", o); back.setAttribute("aria-hidden", !o); } };
}

/** The cards fly in from one pile at the bottom of the screen. */
function deal(cards) {
  if (calm()) return;
  cards.forEach(({ node }, i) => {
    const r = node.getBoundingClientRect(), x = innerWidth / 2 - r.left - r.width / 2, y = innerHeight + 60 - r.top;
    node.getAnimations().forEach((a) => a.cancel());
    node.animate([{ transform: `translate(${x}px, ${y}px) rotate(${i % 2 ? 24 : -28}deg)` }, { transform: "none" }],
      { duration: 620 - Math.min(i, 6) * 15, delay: 80 * i - 3 * Math.min(i, 9) ** 2, easing: "cubic-bezier(.2, .9, .25, 1)", fill: "backwards" });
  });
}

const plain = (view, text) => { Object.assign(passage, attrs(/[\u0600-\u06ff]/.test(text.slice(0, 200)) ? "ar" : "")); passage.replaceChildren(text); passage.scrollTop = 0; };
start({
  sets: { read: row, practise: card },
  onLoading(view, text) { plain(view, text); passage.append(el("div", { class: "scan", "aria-hidden": "true" })); },
  onProblem: plain,
  onResults(sets, l, text) {
    highlight(passage, text, sets.read, l);
    document.body.classList.remove("lit"); void document.body.offsetWidth; document.body.classList.add("lit");       // the highlighter sweeps, the questions follow
  },
  onToggle(x, open, one, all) {
    if (!one || !open || !x.src) return;
    all.forEach((o) => { if (o !== x && o.open) { o.open = false; o.set(false); } });                                // one question at a time in Read
    reveal(passage, x);
  },
  onMode(m, sets) { document.body.classList.remove("lit"); if (m === "practise") deal(sets.practise); },
});
