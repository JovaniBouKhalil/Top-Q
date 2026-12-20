// Builds slides/QuestionForge_slides.pptx from slides/numbers.json and figures/.
//   python slides/export_numbers.py && node slides/build_deck.js
// Needs: npm install pptxgenjs react-icons react react-dom sharp
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const FIG = (f) => path.join(ROOT, "figures", f);
const OUT = path.join(__dirname, "QuestionForge_slides.pptx");
const APPLY_THEME = process.env.PPTX_APPLY_THEME; // path to the pptx skill's apply_theme.js

const THEME = {
  name: "QuestionForge",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "1B2A41", lt2: "EEF2F5",
    accent1: "2A7F8E", accent2: "F2A23A", accent3: "C8553D",
    accent4: "6C8EAD", accent5: "9BB7A4", accent6: "8A8F98",
    hlink: "2A7F8E", folHlink: "6C8EAD",
  },
};
const H = THEME.colors; // hex, only where pptxgenjs needs hex (charts, backgrounds, shadows)

// ---------------------------------------------------------------- helpers
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const f3 = (x) => x.toFixed(3);
const M = N.metrics;

async function icon(name, color = "#FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "QuestionForge: multilingual automatic question generation";
  pres.author = "Jovani Bou Khalil, Ziad Boutros, Ralph Alpha, Matteo Luca Homsy";
  const C = pres.SchemeColor;

  // ------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "DARK_TITLE",
    background: { color: H.dk2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 8.4, h: 1.5,
          fontFace: THEME.headFontFace, fontSize: 48, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 },
        text: "Title" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.7, w: 8.4, h: 2.4,
          fontFace: THEME.bodyFontFace, fontSize: 18, color: C.background2, valign: "top", margin: 0 },
        text: "Subtitle" } },
    ],
  });
  pres.defineSlideMaster({
    title: "DARK_LIST",
    background: { color: H.dk2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.7, w: 8.4, h: 1.1,
          fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 },
        text: "Title" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.1, w: 8.4, h: 4.1,
          fontFace: THEME.bodyFontFace, fontSize: 18, color: C.background2, valign: "top", margin: 0 },
        text: "Body" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: H.lt1 },
    margin: [0.4, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9,
          fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 },
        text: "Title" } },
      { text: { text: "QuestionForge · NLP Project 05 · ESIB / USJ",
          options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
  });

  const content = (section, title) => {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };
  const tb = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...o });
  const card = (s, o, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name, ...o });
  const iconCircle = async (s, name, x, y, d, fill, objectName) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName });
    s.addImage({ data: await icon(name), x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5, objectName: objectName + " icon" });
  };
  const bigStat = (s, value, label, x, y, w, color) => {
    tb(s, value, { x, y, w, h: 0.95, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color, valign: "bottom" });
    tb(s, label, { x, y: y + 1.0, w, h: 0.75, fontSize: 14, color: C.text1 });
  };
  const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: "404850", valAxisLabelColor: "6B7280",
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, legendFontSize: 12,
    valGridLine: { color: "E3E7EB", size: 0.75 }, catGridLine: { style: "none" } };

  // ------------------------------------------------------------ 1. title
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Introduction" });
  s.addText("QuestionForge", { placeholder: "title" });
  s.addText([
    { text: "Multilingual automatic question generation with T5Gemma 2 and an answerability checker", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 10 } },
    { text: "NLP Final Project 05 · Very Advanced", options: { breakLine: true, fontSize: 14, color: C.accent2 } },
    { text: "Jovani Bou Khalil · Ziad Boutros · Ralph Alpha · Matteo Luca Homsy · ESIB / USJ", options: { fontSize: 14 } },
  ], { placeholder: "body" });
  s.addShape(pres.shapes.OVAL, { x: 9.9, y: 1.7, w: 2.7, h: 2.7, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "Question motif" });
  s.addImage({ data: await icon("FaQuestion", "#1B2A41"), x: 10.6, y: 2.4, w: 1.3, h: 1.3, objectName: "Question mark" });
  ["EN", "FR", "عربي"].forEach((t, i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.75 + i * 1.0, y: 4.75, w: 0.9, h: 0.5, rectRadius: 0.1,
      fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `Language chip ${i + 1}` });
    tb(s, t, { x: 9.75 + i * 1.0, y: 4.75, w: 0.9, h: 0.5, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
  });

  // ------------------------------------------------------------ 2. task
  s = content("Introduction", "The task: questions a passage can really answer");
  tb(s, [{ text: "“Generate factual questions from educational passages using a pretrained sequence-to-sequence model and assess relevance and answerability.”", options: { italic: true } }],
    { x: 0.6, y: 1.45, w: 12.1, h: 0.8, fontSize: 18, color: C.text2 });
  const tasks = [
    ["FaPenNib", C.accent1, "Generate", "A LoRA-tuned T5Gemma 2 reads a passage with one highlighted sentence and writes a short answer and a question about it."],
    ["FaCheckDouble", C.accent2, "Check", "An XLM-RoBERTa classifier estimates whether the passage really answers the question, and filters or re-ranks."],
    ["FaLanguage", C.accent4, "Three languages", "English, French and Arabic with one model. The demo detects the language itself: the user never picks it."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, { x, y: 2.55, w: 3.9, h: 2.65 }, `Task card ${i + 1}`);
    await iconCircle(s, tasks[i][0], x + 0.3, 2.85, 0.8, tasks[i][1], `Task icon ${i + 1}`);
    tb(s, tasks[i][2], { x: x + 1.3, y: 2.85, w: 2.4, h: 0.8, fontFace: THEME.headFontFace, fontSize: 22, bold: true, color: C.text2, valign: "middle" });
    tb(s, tasks[i][3], { x: x + 0.3, y: 3.85, w: 3.3, h: 1.6, fontSize: 15 });
  }
  tb(s, [
    { text: "Why we rebuilt it: ", options: { bold: true } },
    { text: "our first version (PyTorch, T5 + mT5 + AraT5 + a 4B LLM) was too slow to demo. QuestionForge is one 540M model in Keras 3 + KerasHub, about 0.13 s per question on a T4." },
  ], { x: 0.6, y: 5.55, w: 12.1, h: 0.8, fontSize: 15 });

  // ------------------------------------------------------------ 3. data
  pres.addSection({ title: "Method" });
  s = content("Method", "Data: three open QA datasets, split by article");
  const langName = { en: "English", fr: "French", ar: "Arabic" };
  const rows = [[
    { text: "Language", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
    { text: "Dataset (license)", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
    { text: "Train questions", options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "right" } },
    { text: "Val / test sentences", options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "right" } },
  ]];
  for (const lang of ["en", "fr", "ar"]) {
    const d = N.data.filter((r) => r.lang === lang);
    const by = Object.fromEntries(d.map((r) => [r.split, r]));
    rows.push([langName[lang], `${by.train.dataset} (${by.train.license})`,
      { text: by.train.questions.toLocaleString("en-US"), options: { align: "right" } },
      { text: `${by.validation.groups} / ${by.test.groups}`, options: { align: "right" } }]);
  }
  s.addTable(rows, { x: 0.6, y: 1.55, w: 7.6, colW: [1.4, 3.3, 1.4, 1.5], fontFace: THEME.bodyFontFace, fontSize: 14,
    color: C.text1, border: { type: "solid", pt: 0.75, color: "D5DBE1" }, rowH: 0.5, valign: "middle", objectName: "Dataset table" });
  const trainQ = N.data.filter((r) => r.split === "train").reduce((a, r) => a + r.questions, 0);
  tb(s, [
    { text: "Cleaning: ", options: { bold: true } }, { text: "keep answers that are exact spans of the passage, drop duplicates.", options: { breakLine: true } },
    { text: "Input: ", options: { bold: true } }, { text: "a window of up to 900 characters with the answer sentence between <hl> markers.", options: { breakLine: true } },
    { text: "Evaluation: ", options: { bold: true } }, { text: "every gold question about the same sentence is a reference (multi-reference)." },
  ], { x: 0.6, y: 3.85, w: 7.6, h: 1.6, fontSize: 15, paraSpaceAfter: 6 });
  card(s, { x: 8.7, y: 1.55, w: 4.0, h: 2.35 }, "Stat card questions");
  bigStat(s, trainQ.toLocaleString("en-US"), "training questions in 3 languages (Arabic is the smallest: 1,092)", 9.0, 1.65, 3.5, C.accent1);
  card(s, { x: 8.7, y: 4.1, w: 4.0, h: 2.35 }, "Stat card leakage");
  bigStat(s, "0", "articles shared between train, validation and test (80/10/10 split by title, checked in code)", 9.0, 4.2, 3.5, C.accent2);
  tb(s, "Hugging Face: rajpurkar/squad · AgentPublic/piaf · hsseinmz/arcd", { x: 0.6, y: 5.75, w: 7.6, h: 0.4, fontSize: 12, color: C.accent6 });

  // ------------------------------------------------------------ 4. pipeline
  s = content("Method", "Pipeline: from a passage to checked questions");
  const steps = [
    ["FaFileAlt", "Passage", "EN / FR / AR, language detected automatically"],
    ["FaHighlighter", "Pick key sentences", "definitions, causes, dates, names; skips filler"],
    ["FaPenNib", "T5Gemma 2 + LoRA", "writes “answer <sep> question”"],
    ["FaCheckDouble", "XLM-R checker", "P(answerable | question, passage)"],
    ["FaFileExport", "Filter and export", "drop off-topic or leaking questions; flash cards, answer key"],
  ];
  const fills = [C.accent4, C.accent4, C.accent1, C.accent2, C.accent4];
  for (let i = 0; i < steps.length; i++) {
    const x = 0.6 + i * 2.5;
    await iconCircle(s, steps[i][0], x + 0.6, 1.7, 0.9, fills[i], `Step icon ${i + 1}`);
    tb(s, steps[i][1], { x, y: 2.75, w: 2.1, h: 0.5, fontSize: 17, bold: true, color: C.text2, align: "center" });
    tb(s, steps[i][2], { x, y: 3.25, w: 2.1, h: 0.9, fontSize: 13, align: "center", color: C.text1 });
    if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.75, y: 2.0, w: 0.5, h: 0.3,
      fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `Arrow ${i + 1}` });
  }
  card(s, { x: 0.6, y: 4.5, w: 12.1, h: 2.2 }, "Example card");
  tb(s, "Real example from the test set (multi_r4, greedy)", { x: 0.9, y: 4.65, w: 8, h: 0.4, fontSize: 14, bold: true, color: C.accent1 });
  tb(s, [
    { text: "Input:     ", options: { bold: true } },
    { text: "generate question: … <hl> The park seats 15,000, making it Major League baseball's largest spring training facility by capacity. <hl> …", options: { breakLine: true } },
    { text: "Output:    ", options: { bold: true } },
    { text: "15,000 <sep> How many seats does the park have?", options: { breakLine: true } },
    { text: "Reference: ", options: { bold: true } },
    { text: "How many seats are in the Cubs' Sloan Park training facility?" },
  ], { x: 0.9, y: 5.1, w: 11.5, h: 1.5, fontFace: "Courier New", fontSize: 13, paraSpaceAfter: 4 });

  // ------------------------------------------------------------ 5. models
  s = content("Method", "Three generators, same input and output");
  const models = [
    ["FaListOl", C.accent6, "Template rules", "No learning",
      ["finds a year, number or name in the sentence", "swaps it for a WH word (EN / FR / AR lists)", "lower bound: fast, rigid"]],
    ["FaProjectDiagram", C.accent4, "BiLSTM + attention", "Keras, from scratch",
      ["word-level TextVectorization (30k)", "BiLSTM encoder, LSTM decoder, Luong attention", "learned baseline without pretraining"]],
    ["FaBrain", C.accent1, "T5Gemma 2 + LoRA", "KerasHub, pretrained",
      ["270M encoder + 270M decoder (Gemma 3 based)", `LoRA rank 4 on query/value: ${(N.lora.trainable / 1e6).toFixed(2)}M trainable params (${N.lora.pct.toFixed(1)}%)`, "text-only backbone built from the multimodal checkpoint"]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, { x, y: 1.5, w: 3.9, h: 3.9 }, `Model card ${i + 1}`);
    await iconCircle(s, models[i][0], x + 0.3, 1.8, 0.8, models[i][1], `Model icon ${i + 1}`);
    tb(s, models[i][2], { x: x + 1.25, y: 1.75, w: 2.5, h: 0.5, fontFace: THEME.headFontFace, fontSize: 20, bold: true, color: C.text2 });
    tb(s, models[i][3], { x: x + 1.25, y: 2.25, w: 2.5, h: 0.4, fontSize: 13, italic: true, color: C.accent6 });
    tb(s, models[i][4].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < models[i][4].length - 1 } })),
      { x: x + 0.3, y: 2.95, w: 3.3, h: 3.0, fontSize: 15, paraSpaceAfter: 8 });
  }
  tb(s, "All three read the same highlighted window and must output an answer and a question, so the comparison is fair.",
    { x: 0.6, y: 5.7, w: 12.1, h: 0.5, fontSize: 15, color: C.text2 });

  // ------------------------------------------------------------ 6. experiments
  s = content("Method", "Experiments: what each configuration tests");
  const ex = [
    ["multi_r4", "EN + FR + AR, LoRA rank 4", `Selected on validation ROUGE-L (${f3(N.val_rougeL.multi_r4)} vs ${f3(N.val_rougeL.multi_r8)})`],
    ["multi_r8", "EN + FR + AR, LoRA rank 8", "Does a larger adapter help?"],
    ["en_r8", "English only, LoRA rank 8", "Does multilingual training help French and Arabic?"],
    ["multi_r4 + rerank", "4 nucleus samples, best by checker", "Does checker re-ranking beat greedy decoding?"],
  ];
  const exRows = [[
    { text: "Configuration", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
    { text: "Setting", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
    { text: "Question it answers", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
  ], ...ex.map((r) => [{ text: r[0], options: { bold: true, fontFace: "Courier New" } }, r[1], r[2]])];
  s.addTable(exRows, { x: 0.6, y: 1.55, w: 12.1, colW: [2.6, 4.2, 5.3], fontFace: THEME.bodyFontFace, fontSize: 15, color: C.text1,
    border: { type: "solid", pt: 0.75, color: "D5DBE1" }, rowH: 0.55, valign: "middle", objectName: "Experiment table" });
  const exNotes = [
    ["FaCogs", "Training", "AdamW 2e-4, 1 epoch, batch 8, 320 / 64 tokens, Colab T4 (JAX)"],
    ["FaRulerCombined", "Metrics", "BLEU-4, chrF++, ROUGE-L, answerability, grounding, leakage, well-formedness"],
    ["FaBalanceScale", "Statistics", "95% paragraph-bootstrap intervals and paired bootstrap tests"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    await iconCircle(s, exNotes[i][0], x, 4.85, 0.7, C.accent1, `Setup icon ${i + 1}`);
    tb(s, exNotes[i][1], { x: x + 0.9, y: 4.8, w: 3.0, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
    tb(s, exNotes[i][2], { x: x + 0.9, y: 5.2, w: 3.0, h: 1.2, fontSize: 14 });
  }

  // ------------------------------------------------------------ 7. results overall
  pres.addSection({ title: "Results" });
  s = content("Results", "T5Gemma 2 beats both baselines on the test set");
  const order = ["Template", "BiLSTM", "multi_r4", "multi_r8", "en_r8", "multi_r4 + rerank"];
  s.addChart(pres.charts.BAR, [{ name: "ROUGE-L", labels: order, values: order.map((k) => M[k].all.rougeL) }], {
    x: 0.6, y: 1.45, w: 7.6, h: 5.2, barDir: "col", ...chartText,
    chartColors: ["8A8F98", "8A8F98", "2A7F8E", "6C8EAD", "6C8EAD", "6C8EAD"], showLegend: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelColor: "1B1F24",
    showTitle: true, title: "ROUGE-L on 638 test sentences (EN + FR + AR)", titleFontSize: 14, titleColor: "1B2A41",
    valAxisMinVal: 0, valAxisMaxVal: 0.35, valAxisLabelFormatCode: "0.00", objectName: "ROUGE-L chart",
  });
  const vt = N.vs_template_rougeL;
  card(s, { x: 8.7, y: 1.45, w: 4.0, h: 2.45 }, "Stat card gain");
  bigStat(s, `+${(Math.round(vt.diff * 1000) / 1000).toFixed(3)}`, `ROUGE-L over the template, 95% CI [${vt.lo.toFixed(3)}, ${vt.hi.toFixed(3)}]: significant`, 9.0, 1.55, 3.5, C.accent1);
  card(s, { x: 8.7, y: 4.1, w: 4.0, h: 2.55 }, "Stat card BLEU");
  bigStat(s, `${pct(M.multi_r4.all.well_formed, 0)}`, `well-formed questions vs ${pct(M.Template.all.well_formed, 0)} for the template; BLEU ${M.multi_r4.all.BLEU.toFixed(1)} vs ${M.Template.all.BLEU.toFixed(1)}`, 9.0, 4.2, 3.5, C.text2);
  s.addNotes(`Rank 4 and rank 8 are equivalent (difference ${f3(N.vs_r8_rougeL.diff)}, CI [${f3(N.vs_r8_rougeL.lo)}, ${f3(N.vs_r8_rougeL.hi)}]). Re-ranking is more answerable (${pct(M["multi_r4 + rerank"].all.answerable)}) but further from the human wording. chrF is higher for the template (${M.Template.all.chrF.toFixed(1)} vs ${M.multi_r4.all.chrF.toFixed(1)}) because it copies the sentence almost word for word: character overlap rewards copying. ROUGE-L and BLEU reward the reformulation real questions use. The BiLSTM collapsed to repeating frequent words with the answer-first targets: a from-scratch model with 6k examples is not enough.`);

  // ------------------------------------------------------------ 8. per language
  s = content("Results", "Training on all three languages helps French and Arabic");
  const langs = ["en", "fr", "ar"];
  s.addChart(pres.charts.BAR, ["Template", "en_r8", "multi_r4"].map((k) => ({
    name: k === "en_r8" ? "en_r8 (English only)" : k === "multi_r4" ? "multi_r4 (EN + FR + AR)" : k,
    labels: ["English", "French", "Arabic"], values: langs.map((l) => M[k][l].rougeL) })), {
    x: 0.6, y: 1.45, w: 7.6, h: 5.2, barDir: "col", barGrouping: "clustered", ...chartText,
    chartColors: ["8A8F98", "6C8EAD", "2A7F8E"], showLegend: true, legendPos: "b",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelColor: "1B1F24", dataLabelFontSize: 11,
    showTitle: true, title: "ROUGE-L by language (test)", titleFontSize: 14, titleColor: "1B2A41",
    valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", objectName: "Per-language chart",
  });
  const arGain = M.multi_r4.ar.rougeL / M.en_r8.ar.rougeL - 1;
  card(s, { x: 8.7, y: 1.45, w: 4.0, h: 2.45 }, "Stat card Arabic");
  bigStat(s, `+${pct(arGain, 0)}`, `Arabic ROUGE-L when FR + AR data is added (${f3(M.en_r8.ar.rougeL)} → ${f3(M.multi_r4.ar.rougeL)})`, 9.0, 1.55, 3.5, C.accent1);
  tb(s, [
    { text: "French also gains ", options: { bold: true } },
    { text: `(${f3(M.en_r8.fr.rougeL)} → ${f3(M.multi_r4.fr.rougeL)}); English loses only ${f3(M.en_r8.en.rougeL - M.multi_r4.en.rougeL)}.`, options: { breakLine: true } },
    { text: "Arabic is the hardest: ", options: { bold: true } },
    { text: "least training data (1,092 questions) and only 98 test sentences, so its confidence interval is the widest." },
  ], { x: 8.7, y: 4.15, w: 4.0, h: 2.5, fontSize: 15, paraSpaceAfter: 10 });

  // ------------------------------------------------------------ 9. checker + stress test
  s = content("Results", "The checker: accurate and calibrated, not perfect");
  const ck = N.checker.all;
  const stats = [[pct(ck.accuracy), "accuracy on 2,042 test pairs", C.accent1],
    [ck.AUROC.toFixed(3), "AUROC (EN " + N.checker.en.AUROC.toFixed(3) + " · FR " + N.checker.fr.AUROC.toFixed(3) + " · AR " + N.checker.ar.AUROC.toFixed(3) + ")", C.text2],
    [ck.ECE.toFixed(3), "calibration error: probabilities can be trusted", C.accent2]];
  stats.forEach((st, i) => bigStat(s, st[0], st[1], 0.6 + i * 2.75, 1.3, 2.55, st[2]));
  s.addImage({ path: FIG("checker_confusion_reliability.png"), x: 0.6, y: 3.25, w: 7.7, h: 3.08, objectName: "Confusion matrix and reliability diagram" });
  s.addChart(pres.charts.BAR, [
    { name: "Gold question", labels: ["EN", "FR", "AR"], values: langs.map((l) => N.probe[l].original) },
    { name: "+ “on Mars”", labels: ["EN", "FR", "AR"], values: langs.map((l) => N.probe[l].probe) },
  ], { x: 8.7, y: 1.3, w: 4.0, h: 4.3, barDir: "col", barGrouping: "clustered", ...chartText,
    chartColors: ["2A7F8E", "C8553D"], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0%", dataLabelColor: "1B1F24", dataLabelFontSize: 10, showTitle: true, title: "Stress test: share accepted", titleFontSize: 13,
    titleColor: "1B2A41", valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisLabelFormatCode: "0%", objectName: "Probe chart" });
  tb(s, `A false premise halves acceptance in FR and AR, but English still accepts ${pct(N.probe.en.probe, 0)}: the checker partly matches words.`,
    { x: 8.7, y: 5.7, w: 4.0, h: 1.0, fontSize: 13 });
  s.addNotes("XLM-RoBERTa base (100 languages) with LoRA rank 16 and a classification head. Balanced pairs: answerable (gold question + its passage), hard negatives (question from another paragraph of the same article) and easy negatives (another article). Probe: add 'on Mars / sur Mars / على كوكب المريخ' to answerable gold questions.");

  // ------------------------------------------------------------ 10. study mode + human evaluation
  pres.addSection({ title: "Analysis" });
  s = content("Analysis", "Study mode keeps the questions humans rate best");
  const HU = N.human.summary, HV = N.human.vs_filter, SF = N.study_filter, HC = N.human.ce_summary, AK = N.answer_check;
  const crit = ["fluency", "relevance", "answerable"];
  const modelKey = Object.keys(HU).find((k) => k !== "template");
  s.addChart(pres.charts.BAR, [
    { name: "Template", labels: ["Fluency", "Relevance", "Answerable"], values: crit.map((c) => HU.template[c]) },
    { name: "Model (all)", labels: ["Fluency", "Relevance", "Answerable"], values: crit.map((c) => HU[modelKey][c]) },
    { name: "Model, kept by study mode", labels: ["Fluency", "Relevance", "Answerable"], values: crit.map((c) => HV.kept_mean[c]) },
  ], { x: 0.6, y: 1.45, w: 7.6, h: 5.0, barDir: "col", barGrouping: "clustered", ...chartText,
    chartColors: ["8A8F98", "6C8EAD", "2A7F8E"], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0", dataLabelColor: "1B1F24", dataLabelFontSize: 11, showTitle: true,
    title: "Blind human ratings (1–3), 60 items, 3 raters", titleFontSize: 14, titleColor: "1B2A41",
    valAxisMinVal: 1, valAxisMaxVal: 3, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0", objectName: "Human rating chart" });
  card(s, { x: 8.7, y: 1.45, w: 4.0, h: 2.45 }, "Stat card filter");
  bigStat(s, `${f3(SF.rougeL_kept)}`, `ROUGE-L of kept questions (${pct(SF.kept_share, 0)}) vs ${f3(SF.rougeL_dropped)} dropped; kept answers always in the text`, 9.0, 1.55, 3.5, C.accent1);
  tb(s, [
    { text: "Humans agree: ", options: { bold: true } },
    { text: `dropped questions score ${HV.dropped_mean.relevance.toFixed(1)} relevance vs ${HV.kept_mean.relevance.toFixed(1)} kept (p = ${HV.p_kept_vs_dropped.relevance.toFixed(2)}).`, options: { breakLine: true } },
    { text: "Wrong answers: ", options: { bold: true } },
    { text: `an XLM-R reader (F1 ${AK.test.all.f1.toFixed(2)}) drops ${pct(AK.test.all.wrong_answer_caught, 0)} of them, ${pct(AK.test.all.right_answer_rejected, 1)} of right ones.`, options: { breakLine: true } },
    { text: "Round 2 (AI / NLP, 1–5): ", options: { bold: true } },
    { text: `fluency ${HC[modelKey].fluency.toFixed(1)} vs ${HC.template.fluency.toFixed(1)}, kappa ${N.human.ce_agreement.mean_pairwise_kappa.fluency.toFixed(2)}.` },
  ], { x: 8.7, y: 4.1, w: 4.0, h: 2.6, fontSize: 13, paraSpaceAfter: 6 });
  s.addNotes(`Model vs template: fluency p < 0.001, relevance p = ${N.human.agreement.mannwhitney_p.relevance}, answerable p = ${N.human.agreement.mannwhitney_p.answerable} (not significant: the template copies the sentence, so it is usually answerable). Filter gain in ROUGE-L ${f3(SF.rougeL_gain)}, 95% CI [${f3(SF.rougeL_gain_ci[0])}, ${f3(SF.rougeL_gain_ci[1])}]. Round-1 agreement: kappa ${N.human.agreement.kappa.B.fluency.toFixed(2)} fluency, ${N.human.agreement.kappa.B.relevance.toFixed(2)} relevance. Round 2 (20 AI/NLP/networking items, 2 raters): raters' complaint was wrong answers, e.g. 'main protocol on the Internet' answered with 'routing packets'. The checker cannot see this (deleting the answer barely changes its score, AUROC 0.47), so a second XLM-R was fine-tuned with LoRA as an extractive reader; a question is dropped when the reader confidently finds a different answer (round-trip consistency, Alberti et al. 2019). It catches that question.`);

  // ------------------------------------------------------------ 11. error analysis -> fixes
  s = content("Analysis", "Error analysis found three bugs, and we fixed them");
  const fixes = [
    ["Empty questions", pct(N.v1.empty_question, 0), pct(N.empty.multi_r4.question, 0),
      "Target “question <sep> answer”: greedy decoding emitted <sep> first.",
      "Answer-first target “answer <sep> question”."],
    ["Checker accuracy", pct(N.v1.checker_accuracy, 0), pct(N.checker.all.accuracy, 0),
      "The (question, passage) pair was read as (inputs, labels).",
      "Explicit pair encoding + unit test, LR 1e-3 with warm-up."],
    ["Empty answers", pct(N.empty_answer_before_fix, 0), pct(N.empty_answer_after_fix, 1),
      "At generation, KerasHub did not add <eos> to the encoder input as in training.",
      "Match the training preprocessing (generator.match_training_encoder)."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, { x, y: 1.5, w: 3.9, h: 4.3 }, `Fix card ${i + 1}`);
    tb(s, fixes[i][0], { x: x + 0.3, y: 1.7, w: 3.3, h: 0.5, fontFace: THEME.headFontFace, fontSize: 20, bold: true, color: C.text2 });
    tb(s, fixes[i][1], { x: x + 0.3, y: 2.25, w: 1.4, h: 0.8, fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.accent3 });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.65, y: 2.45, w: 0.5, h: 0.35, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `Fix arrow ${i + 1}` });
    tb(s, fixes[i][2], { x: x + 2.2, y: 2.25, w: 1.5, h: 0.8, fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.accent1 });
    tb(s, [{ text: "Cause: ", options: { bold: true } }, { text: fixes[i][3] }], { x: x + 0.3, y: 3.3, w: 3.3, h: 1.2, fontSize: 14 });
    tb(s, [{ text: "Fix: ", options: { bold: true } }, { text: fixes[i][4] }], { x: x + 0.3, y: 4.55, w: 3.3, h: 1.1, fontSize: 14 });
  }
  tb(s, `Test ROUGE-L of the multilingual model: ${f3(N.v1.rougeL)} (first run) → ${f3(M.multi_r4.all.rougeL)} (final). Every earlier run is kept in results/.`,
    { x: 0.6, y: 6.05, w: 12.1, h: 0.45, fontSize: 15, color: C.text2 });

  // ------------------------------------------------------------ 12. conclusion + limitations
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "DARK_LIST", sectionTitle: "Conclusion" });
  s.addText("Conclusion", { placeholder: "title" });
  s.addText([
    { text: `One 540M model asks questions in 3 languages and beats both baselines (ROUGE-L ${f3(M.multi_r4.all.rougeL)} vs ${f3(M.Template.all.rougeL)}; humans: fluency ${HU[modelKey].fluency.toFixed(1)} vs ${HU.template.fluency.toFixed(1)}).`, options: { bullet: true, breakLine: true } },
    { text: `Multilingual training lifts Arabic by ${pct(arGain, 0)}; the checker reaches AUROC ${N.checker.all.AUROC.toFixed(3)}.`, options: { bullet: true, breakLine: true } },
    { text: "Study mode turns a chapter into checked revision questions on a laptop CPU; a second reader drops questions shown with the wrong answer.", options: { bullet: true, breakLine: true } },
    { text: "Limits: reference metrics miss good paraphrases, little Arabic data, checker partly matches words, small human study.", options: { bullet: true } },
  ], { placeholder: "body", paraSpaceAfter: 10, fontSize: 17 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.6, y: 2.0, w: 3.1, h: 3.4, rectRadius: 0.15, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Demo card" });
  s.addImage({ data: await icon("FaDesktop"), x: 10.65, y: 2.3, w: 1.0, h: 1.0, objectName: "Demo icon" });
  tb(s, "Live demo", { x: 9.8, y: 3.45, w: 2.7, h: 0.5, fontSize: 22, bold: true, color: C.background1, align: "center", fontFace: THEME.headFontFace });
  tb(s, "Upload a chapter (PDF, Word, text): flash cards + answer key, language detected", { x: 9.8, y: 4.0, w: 2.7, h: 1.2, fontSize: 14, color: C.background1, align: "center" });
  tb(s, "github.com/JovaniBouKhalil/Top-Q", { x: 0.8, y: 6.45, w: 8, h: 0.4, fontSize: 14, color: C.accent2 });

  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
