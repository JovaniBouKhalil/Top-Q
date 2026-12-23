/* The tool's features: text, files, jobs, errors, two ways to study, export, print, keyboard.
   How things look and move is in app.js: start({ sets, onResults, onToggle, onMode, onLoading, onProblem }). */
import { $, api, attrs, el } from "./ui.js";

const EXAMPLE = { en: "Cells and energy", fr: "La Révolution française", ar: "نهر النيل" };
const STAGES = [["reading", "Reading your text"], ["writing", "Writing questions"], ["checking", "Checking that the text answers them"], ["verifying", "Confirming the answers"]];
const store = { get: (k) => { try { return sessionStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { v === null ? sessionStorage.removeItem(k) : sessionStorage.setItem(k, v); } catch { /* private mode */ } } };

/** Button with a real menu: arrows, Home/End, Escape, click outside. */
function menu(label, entries) {
  const list = el("div", { role: "menu", class: "menu", hidden: "" }), btn = el("button", { type: "button", class: "quiet", "aria-haspopup": "menu", "aria-expanded": "false" }, label);
  const items = entries.map(([text, run]) => el("button", { type: "button", role: "menuitem", tabindex: -1, onclick: () => { close(true); run(btn); } }, text));
  list.append(...items);
  const open = (i) => { list.hidden = false; btn.setAttribute("aria-expanded", "true"); items.at(i).focus(); };
  const close = (back) => { list.hidden = true; btn.setAttribute("aria-expanded", "false"); if (back) btn.focus(); };
  const box = el("div", { class: "export" }, btn, list);
  btn.addEventListener("click", () => list.hidden ? open(0) : close(true));
  btn.addEventListener("keydown", (e) => { if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); open(e.key === "ArrowDown" ? 0 : -1); } });
  list.addEventListener("keydown", (e) => {
    const at = items.indexOf(document.activeElement), to = { ArrowDown: (at + 1) % items.length, ArrowUp: (at - 1 + items.length) % items.length, Home: 0, End: items.length - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); items[to].focus(); } else if (e.key === "Escape") { e.stopPropagation(); close(true); }
  });
  box.addEventListener("focusout", (e) => { if (!box.contains(e.relatedTarget) && !list.hidden) close(false); });
  return box;
}

export function start(design) {
  const text = $("text"), view = $("view"), live = $("live"), body = document.body;
  let max = 240000, models = "loading", busy = false, examples = [], sets = null, parts = null;
  const state = (s) => { body.dataset.state = s; delete body.dataset.editing; delete body.dataset.mode; };
  const announce = (t) => { live.textContent = ""; setTimeout(() => { live.textContent = t; }, 60); };
  const say = (m, bad) => { $("form-msg").textContent = m || ""; $("form-msg").hidden = !m; $("form-msg").classList.toggle("bad", !!bad); };
  const counted = () => { $("count").textContent = `${text.value.length.toLocaleString("en")} of ${max.toLocaleString("en")} characters`; store.set("qf-text", text.value); };
  const setBusy = (on) => { busy = on; $("go").disabled = on; };
  const edit = () => { body.dataset.editing = "1"; $("keep").hidden = body.dataset.state !== "results"; text.focus(); };

  /* ----- results ----- */
  const list = () => sets[body.dataset.mode];
  const sync = () => { parts.main.textContent = list().every((x) => x.open) ? "Hide all answers" : "Show all answers"; };
  function setOpen(x, open, one) {
    if (x.open === open) return;
    x.open = open; x.set(open); design.onToggle?.(x, open, one, list());
    if (one) { sync(); if (open) announce(`Answer: ${x.q.answer}`); }
  }
  /** Make one item per question, with a button that opens it and arrow keys to move between them. */
  function build(make, qs, l) {
    const made = qs.map((q, i) => Object.assign(make(q, i, l), { q, i, open: false }));
    made.forEach((x, i) => {
      x.set(false); x.toggle = (o = !x.open) => setOpen(x, o, true);
      x.button.addEventListener("click", () => x.toggle());
      x.button.addEventListener("keydown", (e) => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (d && made[i + d]) { e.preventDefault(); made[i + d].button.focus(); } });
    });
    return made;
  }
  /** Read: questions beside the text. Practise: the same questions as cards. */
  function mode(m) {
    if (body.dataset.mode === m) return;
    body.dataset.mode = m;
    for (const k in parts.modes) parts.modes[k].setAttribute("aria-pressed", k === m);
    if (m === "practise") sets.practise.forEach((x) => setOpen(x, false, false));      // always start with the answers hidden
    sync(); scrollTo(0, 0); design.onMode?.(m, sets);
  }
  function results(r, passage, saved, asked) {
    const l = attrs(r.language), qs = r.questions;
    const removed = r.rejected.length ? el("details", { class: "removed" }, el("summary", {}, `${r.rejected.length} ${r.rejected.length === 1 ? "question" : "questions"} not used`),
      el("ul", {}, ...r.rejected.map((c) => el("li", {}, el("span", { class: "rq", ...l }, c.question || "(empty)"), el("span", { class: "why" }, c.reason === "checker: not answerable" ? "The text does not clearly answer it." : c.reason[0].toUpperCase() + c.reason.slice(1) + "."))))) : null;
    if (!qs.length) { problem("No question passed the checks", "Use a longer text with clear facts, such as definitions, dates or names.", removed); return; }
    state("results"); body.dataset.mode = "read";
    sets = { read: build(design.sets.read, qs, l), practise: build(design.sets.practise, qs, l) };
    const button = (cls, text, run, more) => el("button", { type: "button", class: cls, onclick: run, ...more }, text);
    parts = {
      title: el("h1", { tabindex: -1, id: "title" }, `${qs.length} ${qs.length === 1 ? "question" : "questions"}`),
      main: button("main", "Show all answers", () => { const open = !list().every((x) => x.open); list().forEach((x) => setOpen(x, open, false)); sync(); }),
      modes: { read: button("", "Read", () => mode("read"), { "aria-pressed": "true" }), practise: button("", "Practise", () => mode("practise"), { "aria-pressed": "false" }) },
    };
    const short = !saved && qs.length < asked;
    view.replaceChildren(
      el("div", { class: "head" }, parts.title, el("div", { class: "modes", role: "group", "aria-label": "How to study" }, parts.modes.read, parts.modes.practise),
        el("p", { class: short ? "note" : "note extra" }, short ? `You asked for ${asked}. ${qs.length} passed the checks. A longer text gives more.` : "Choose a question to see its answer."),
        el("div", { class: "actions" }, parts.main,
          menu("Export", [["Copy", (b) => copy(qs, b)], ["Download for Excel", () => excel(qs)], ["Print worksheet", () => print()]]), button("quiet", "Change text", edit))),
      el("ol", { class: "list" }, ...sets.read.map((x) => x.node)), el("ol", { class: "deck" }, ...sets.practise.map((x) => x.node)), ...(removed ? [removed] : []));
    $("sheet").replaceChildren(el("h1", {}, "Revision questions"), el("ol", {}, ...qs.map((q) => el("li", l, q.question))), el("section", {}, el("h2", {}, "Answers"), el("ol", {}, ...qs.map((q) => el("li", l, q.answer)))));
    design.onResults?.(sets, l, passage);
    return parts.title;
  }
  async function copy(qs, b) {
    let done = "Copied";
    try { await navigator.clipboard.writeText(qs.map((q, i) => `${i + 1}. ${q.question}\n${q.answer}`).join("\n\n")); } catch { done = "Could not copy"; }
    b.textContent = done; announce(done); setTimeout(() => { b.textContent = "Export"; }, 1800);
  }
  function excel(qs) {
    const cell = (v) => `"${String(v).replace(/^(?=[=+\-@\t\r])/, "'").replaceAll('"', '""')}"`;     // no formulas
    const rows = [["Question", "Answer", "Source sentence", "Answer confirmed"], ...qs.map((q) => [q.question, q.answer, q.source, q.verified ? "yes" : "please check"])];
    const a = el("a", { href: URL.createObjectURL(new Blob(["\ufeff" + rows.map((r) => r.map(cell).join(",")).join("\r\n")], { type: "text/csv" })), download: "questions.csv" });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  /* ----- loading and errors ----- */
  function loading() {
    state("loading");
    parts = { title: el("h1", { tabindex: -1 }, "Writing your questions"), line: el("p", { class: "note" }), li: STAGES.map(([, t]) => el("li", {}, t)) };
    view.replaceChildren(el("div", { class: "head" }, parts.title, parts.line), el("ol", { class: "stages" }, ...parts.li));
    design.onLoading?.(view, text.value);
  }
  function progress(job, began) {
    const now = STAGES.findIndex(([k]) => k === job.stage), waiting = job.status === "waiting";
    parts.line.textContent = !waiting ? `${Math.round((Date.now() - began) / 1000)} seconds so far. A short chapter usually takes less than a minute.`
      : models !== "ready" ? "The models are starting. This can take a few minutes. Keep this page open." : job.ahead ? `${job.ahead} ${job.ahead === 1 ? "request is" : "requests are"} ahead of yours. Keep this page open.` : "Starting now.";
    parts.li.forEach((x, i) => { x.className = i === now ? "now" : i < now ? "done" : ""; i === now ? x.setAttribute("aria-current", "step") : x.removeAttribute("aria-current"); });
  }
  function problem(title, message, extra) {
    state("error");
    const h = el("h1", { tabindex: -1 }, title);
    view.replaceChildren(el("div", { class: "head" }, h, el("p", { class: "note" }, message), el("div", { class: "actions" }, el("button", { type: "button", class: "main", onclick: () => $("form").requestSubmit() }, "Try again"), el("button", { type: "button", class: "quiet", onclick: edit }, "Change text"))), ...(extra ? [extra] : []));
    design.onProblem?.(view, text.value); h.focus({ preventScroll: true });
  }

  /* ----- jobs ----- */
  const checkModels = async () => { const s = await api("status").catch(() => null); if (s) { models = s.models; max = s.max_chars; } };
  async function follow(id, asked) {
    setBusy(true); store.set("qf-job", JSON.stringify([id, asked])); loading(); scrollTo(0, 0);
    const began = Date.now(); let misses = 0;
    for (;;) {
      try {
        const job = await api("jobs/" + id); misses = 0;
        if (job.status === "done") { results(job.result, text.value, false, asked)?.focus({ preventScroll: true }); break; }
        if (job.status === "failed") { problem("Your questions could not be written", "Your text is still here. Try again, or use a shorter part of it."); break; }
        if (models !== "ready") await checkModels();
        if (models === "error") { problem("The models did not start", "Come back in a few minutes. Your text stays in this tab."); break; }
        progress(job, began);
      } catch (e) { if (!e.offline || ++misses > 15) { store.set("qf-job", null); problem("The connection was lost", e.message); break; } }
      await new Promise((r) => setTimeout(r, 1000));
    }
    setBusy(false);
  }
  $("form").addEventListener("submit", async (e) => {
    e.preventDefault(); if (busy) return;
    const t = text.value.trim(), asked = Number($("n").value);
    if (t.length < 80 || t.length > max) {
      if (body.dataset.state !== "empty") edit();
      say(t.length < 80 ? "Add a longer text: at least two or three sentences." : `This text is too long. Shorten it to ${max.toLocaleString("en")} characters.`, true); text.focus(); return;
    }
    say(""); setBusy(true);
    try { const { id } = await api("jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: t, count: asked }) }); await follow(id, asked); }
    catch (err) { setBusy(false); problem("Your questions were not started", err.message); }
  });
  $("keep").addEventListener("click", () => { delete body.dataset.editing; $("title")?.focus(); });

  /* ----- files and examples ----- */
  async function upload(file) {
    if (!file || busy) return;
    if (!/\.(pdf|docx|txt)$/i.test(file.name)) { say("Use a PDF, Word (.docx) or text file.", true); return; }
    if (file.size > 20 * 1024 * 1024) { say("This file is larger than 20 MB. Use a smaller one.", true); return; }
    $("file-label").textContent = "Reading file"; say("");
    try {
      const r = await api("extract?name=file" + file.name.slice(file.name.lastIndexOf(".")).toLowerCase(), { method: "POST", body: file });
      text.value = r.text; counted();
      say(r.shortened ? `The first ${max.toLocaleString("en")} characters of ${file.name} were added. The rest was too long.` : `The text of ${file.name} was added. Check it, then create your questions.`);
    } catch (e) { say(e.message, true); }
    $("file-label").textContent = "Upload a file"; $("file").value = "";
  }
  $("file").addEventListener("change", (e) => upload(e.target.files[0]));
  text.addEventListener("dragover", (e) => { e.preventDefault(); text.classList.add("drop"); });
  text.addEventListener("dragleave", () => text.classList.remove("drop"));
  text.addEventListener("drop", (e) => { text.classList.remove("drop"); if (e.dataTransfer.files.length) { e.preventDefault(); upload(e.dataTransfer.files[0]); } });
  text.addEventListener("input", counted);
  function openExample(ex) {
    if (busy) return;
    if (text.value.trim() && !examples.some((x) => x.text.trim() === text.value.trim()) && !confirm("Replace your text with the example?")) return;
    text.value = ex.text; counted(); say(""); store.set("qf-job", null); scrollTo(0, 0);
    results(ex.result, ex.text, true)?.focus({ preventScroll: true });
  }

  /* ----- start ----- */
  (async () => {
    for (let i = 3; i <= 15; i++) $("n").append(el("option", { value: i }, String(i)));
    $("n").value = "6";
    await checkModels();
    const all = await api("examples").catch(() => []);
    examples = ["en", "fr", "ar"].map((c) => all.filter((x) => x.result.language === c).sort((a, b) => a.text.length - b.text.length)[0]).filter(Boolean);
    const nlp = all.find((x) => x.name.includes("NLP"));
    $("examples").append(...[...examples, nlp].filter(Boolean).map((ex) => el("button", { type: "button", class: "quiet", onclick: () => openExample(ex) }, el("bdi", {}, ex === nlp ? "Language models" : EXAMPLE[ex.result.language]))));
    text.value = store.get("qf-text") || ""; state("empty"); counted();
    const job = store.get("qf-job"); if (job) await follow(...JSON.parse(job));
  })();
}
