/* Shared by the start page and the tool. Text from users and models is only inserted as text, never as HTML. */
export const $ = (id) => document.getElementById(id);

/** el("p", { class: "note" }, "text", child) */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}
export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
/** language of a result -> attributes for its text */
export const attrs = (code) => ({ lang: code, dir: code === "ar" ? "rtl" : "ltr" });

/** GET or POST; throws an Error whose message can be shown to the visitor */
export async function api(path, options) {
  let res;
  try { res = await fetch("api/" + path, options); } catch { throw Object.assign(new Error("The site can’t be reached. Check your connection, then try again."), { offline: true }); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "The request did not work. Try again.");
  return data;
}

/** Source sentence, with the answer marked when it appears word for word. */
export function source(q) {
  const i = q.source.toLowerCase().indexOf(q.answer.toLowerCase());
  return i < 0 ? [q.source] : [q.source.slice(0, i), el("mark", {}, q.source.slice(i, i + q.answer.length)), q.source.slice(i + q.answer.length)];
}
export const verdict = (q, cls) => el("span", { class: q.verified ? cls : cls + " warn", lang: "en", dir: "ltr" }, q.verified ? "Confirmed by a second model." : "Check this one. A second model was not sure.");

/** One question of the list beside the text. */
export function row(q, i, l) {
  const src = el("p", { class: "src" }, ...source(q));
  const ans = el("div", { class: "ans", id: "a" + i }, el("div", {}, el("p", { class: "a" }, q.answer), src, verdict(q, "ver")));
  const button = el("button", { type: "button", class: "ask", "aria-expanded": "false", "aria-controls": "a" + i }, el("span", { class: "num" }, String(i + 1)), el("span", { class: "txt" }, q.question));
  const node = el("li", { class: "q", ...l, style: `--i:${i}` }, button, ans);
  const x = { node, button, src, span: null, set: (o) => { node.classList.toggle("open", o); button.setAttribute("aria-expanded", o); ans.inert = !o; x.span?.classList.toggle("on", o); } };
  return x;
}

/** Find a cleaned source sentence in the original text, whatever its spaces and line breaks. */
function place(text, src, from) {
  const re = new RegExp(src.trim().split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+"), "g");
  re.lastIndex = from; return re.exec(text);
}

/** Write the text with one highlighted, clickable sentence per question. */
export function highlight(box, text, rows, l) {
  box.replaceChildren(); box.lang = l.lang; box.dir = l.dir;
  let at = 0;
  for (const x of rows) {
    const m = place(text, x.q.source, at);
    if (!m) continue;                                   // not found: the sentence stays under its answer
    const s = m[0], k = s.toLowerCase().indexOf(x.q.answer.toLowerCase()), n = x.q.answer.length;
    x.span = el("span", { class: "s", style: `--i:${x.i}`, onclick: () => { x.toggle(); x.node.scrollIntoView({ block: "nearest" }); } },
      el("button", { type: "button", class: "tag", "aria-label": `Question ${x.i + 1}` }, String(x.i + 1)),
      ...(k < 0 ? [s] : [s.slice(0, k), el("span", { class: "hit" }, s.slice(k, k + n)), s.slice(k + n)]));
    x.src.hidden = true; box.append(text.slice(at, m.index), x.span); at = m.index + s.length;
  }
  box.append(text.slice(at)); box.scrollTop = 0;
}

/** Scroll the text, not the page, until the sentence of a question is in the middle. */
export function reveal(box, x) {
  if (x.span) box.scrollTo({ top: x.span.offsetTop - (box.clientHeight - Math.min(x.span.offsetHeight, box.clientHeight)) / 2, behavior: calm() ? "auto" : "smooth" });
}
