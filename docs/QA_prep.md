# QuestionForge: technical Q&A preparation

Short answers to the questions the jury is most likely to ask. Numbers come from `results/`.
Numbers are from the final test run (`results/`).

## Task and data

**What exactly does the model do?**
Input: a passage with one sentence wrapped in `<hl>` … `<hl>`. Output: `answer <sep> question`, a short answer copied from that sentence, then a question whose answer it is. The highlight decides *where* the question comes from; the demo chooses the sentences.

**Where does the data come from?**
SQuAD v1.1 (EN), PIAF (FR), ARCD (AR), all on Hugging Face. They are extractive QA datasets: a human wrote each question for a Wikipedia paragraph and marked the answer span. We reverse them: paragraph + answer sentence → question.

**Why only 2,500 training questions per language?**
So that every language gets a similar weight (ARCD only has 1,092), and one LoRA epoch fits in about 10 minutes on a free T4. The rubric accepts a justified subset.

**How do you avoid leakage?**
The split is by Wikipedia article title (80/10/10), not by question, so no paragraph or article appears in two splits. `data.check_no_leakage()` asserts it. Many questions share a paragraph, so a random split by question would leak.

**Why several references per input?**
Many questions are valid for one sentence. We group all human questions about the same highlighted sentence and score against all of them (multi-reference BLEU / ROUGE), which is fairer than one reference.

## Models

**Why T5Gemma 2 and not GPT-2 or BERT?**
Question generation is sequence-to-sequence: read a passage, write a new sentence. T5Gemma 2 is an encoder-decoder model (270M encoder + 270M decoder) in KerasHub, multilingual, and small enough for a T4 and a laptop CPU. BERT has no decoder; GPT-2 is English-only and decoder-only.

**What is LoRA and why use it?**
LoRA freezes the pretrained weights W and learns a low-rank update B·A (rank 8 or 4) on the attention query and value projections. Only about 1.07 million parameters (0.2 %) are trained, so training fits a free GPU and an adapter file is 4 MB instead of 2 GB.

**Why answer-first (`answer <sep> question`)?**
Our first run used question-first. In 29 % of cases the model produced `<sep>` immediately and no question: the first word of a question is uncertain, `<sep>` is one consistent token. Answer-first starts with an easy copy from the passage and conditions the question on that answer (answer-aware question generation).

**What was the empty-answer bug?**
After answer-first, 44 % of answers were still empty, on the *same* passages that failed in v1. KerasHub's training preprocessing ends every encoder input with `<eos>` and truncates it to 320 tokens; its generation preprocessing adds no `<eos>`. The model saw a kind of input at generation that it never saw in training. `generator.match_training_encoder` packs the input as in training. No retraining was needed: grounded answers on validation went from 55 % to 96 %.

**Why is there no beam search?**
KerasHub 0.34's BeamSampler does not support T5Gemma 2's encoder-decoder cache. Our wider search is sample-and-rerank: 4 top-p samples, and the XLM-R checker picks the best one.

**What is the answerability checker?**
XLM-RoBERTa base (multilingual encoder) with LoRA rank 16 and a 2-class head. Input: the pair (question, passage). Positives are real SQuAD/PIAF/ARCD questions with their passage; negatives are the same questions paired with a passage from another article. Test: accuracy 0.924, F1 0.924, AUROC 0.978, ECE 0.015.

**Isn't that negative sampling too easy?**
Partly, yes. That is why we added the Mars probe: we rewrite answerable questions with a false premise ("…on Mars?"). Acceptance drops from 0.97 to 0.76 (EN), 0.84 to 0.45 (FR) and 0.92 to 0.45 (AR). The checker reacts to the false premise, but it also shows the limit: it looks at topic overlap more than at the exact facts.

**Why does the BiLSTM baseline fail?**
It is trained from scratch on 7,500 pairs with a 30k-word vocabulary, and it has to learn the language, copying, and three languages at once. It collapses to the most frequent tokens ("the the the"). This is the expected result for a small LSTM without pretraining or a copy mechanism. It shows why pretraining matters. The template baseline (rule-based: replaces the answer with a question word) is the meaningful baseline.

## Evaluation

**Which metrics, and why?**
- BLEU and chrF++ (character n-grams, better for Arabic and French morphology), and ROUGE-L, all against the human questions, with bootstrap 95 % CI;
- reference-free: well-formed (ends with "?", 3 to 30 words), answer grounded (the answer is in the passage), answer leak (the answer appears in its own question), relevance (share of content words from the passage), and answerable (the checker's P ≥ 0.5);
- for the checker: accuracy, F1, AUROC, ECE, Brier, reliability diagram, risk-coverage curve.

**Is the model really better than the template?**
Paired bootstrap over passages, ROUGE-L difference: +0.087 with 95 % CI [0.071, 0.103]. The interval does not include 0.

**Multilingual or English-only?**
On Arabic, the multilingual adapter is much better than the English-only adapter (0.273 vs 0.174 ROUGE-L), and it does not lose much on English.

**How did you choose the final configuration?**
On the validation set (ROUGE-L), never on test. After the fix, the selection is multi_r4 (0.327) vs multi_r8 (0.319) vs en_r8 (0.284). The test set is used once.

**Did humans evaluate the questions?**
Yes. 60 blinded items (template vs model, 10 passages per language), each rated by two team members for fluency, relevance and answerability (1 to 3). Agreement is reported as quadratic-weighted Cohen's kappa. Items 1–30 were rated by one person (the fourth rater did not finish), items 31–60 by two. Model vs template: fluency 2.70 vs 1.43 (p < 0.001), relevance 2.42 vs 2.02 (p = 0.004), answerable 2.43 vs 2.32 (not significant: the template copies the sentence, so it is usually answerable). Kappa on the shared items: fluency 0.55, relevance 0.20, answerable 0.25, so relevance is hard to judge consistently. The questions the study filter keeps score 2.59 relevance and 2.59 answerable, against 1.86 and 1.93 for the ones it drops (p ≈ 0.02).

A second round on AI / NLP / networking passages (20 items, 1–5 scale, two raters) gives the same picture: fluency 4.45 vs 2.50 (p = 0.002, kappa 0.79), relevance 3.65 vs 3.15, answerable 3.80 vs 3.55. Fluency is the template's problem, not the model's; the model's remaining errors are mostly a wrong answer type (asks for the protocol, answers with the layer's role).

**Doesn't it just copy the sentence and put "what" in front?**
That is what the template baseline does: its questions copy 24 words in a row on average and are 30 words long. Our model's questions are 9 words long (humans: 9.5), copy at most about 4 words in a row (humans: 2.3), and 31 % of their content words are not in the sentence (humans: 53 %). So it rephrases, but less than a human (`results/copying.csv`).

**Your raters said some answers were wrong. What did you do?**
The checker only judges whether the passage is about the question, so it cannot notice a wrong answer (deleting the answer from the passage barely changes its score, AUROC 0.47). We fine-tuned a second XLM-R with LoRA as an extractive reader on our training questions and drop a question when the reader confidently finds a different answer (round-trip consistency, Alberti et al. 2019). Test: reader F1 0.63; at the threshold chosen on validation it catches 42 % of wrong answers and rejects 3.4 % of right ones. It catches the "main protocol on the Internet → routing packets" question that both raters marked down (it reads "IP").

**Why a second model and not the checker?**
A small head on the checker's frozen encoder read answers too poorly (F1 0.28): the checker's encoder was tuned for a yes/no decision, not to point at words. Fine-tuning with LoRA saves only 14 MB; the base model is the same XLM-R preset, already downloaded.

## Demo / study mode

**How is the language detected?**
Rule-based: more than 30 % Arabic-script letters → Arabic; otherwise count French vs English function words. It has 100 % accuracy on our test passages and needs no download.

**How does study mode choose questions?**
1. It scores each sentence for study value: definitions, causes, dates, numbers and names score high; filler such as "In this chapter…" or "See Figure 2" is skipped. It spreads the picks over the chapter.
2. It generates one question per picked sentence (or 3 in best-quality mode).
3. It rejects a question if: there is no answer, it is not a question, the answer is not in the text, the answer comes from another sentence, the question is about another sentence, it gives its answer away, the answer is too long or too short, it is too vague or says "this X" without context, the answer is the wrong type (not a number for "how many", not a date for "when"), or the checker's P < 0.5. Before that, PDFs made of slides are cleaned: page numbers, banners, repeated footers, headings and table rows are removed.
4. It removes duplicates (the same answer, or 60 % shared words).

**Does the filter help?**
On the test set, kept questions have ROUGE-L 0.352 vs 0.243 for dropped ones, and 100 % grounded answers (`results/study_filter.csv`).

**How fast is it?**
A 6-question chapter takes about 8 to 18 s on a laptop CPU in fast mode. The model is warmed up at start-up. Inputs are padded to a few fixed lengths so JAX does not recompile for every new passage.

## Limitations (say them before they are asked)
- The questions are factual and extractive (who / what / when / how many), like SQuAD. There are no "why" or "explain" questions, because the training data has almost none.
- The model is 270M + 270M: answers are sometimes partial or from a neighbouring sentence. The filter catches many of these but not all.
- Arabic is the weakest language (only 1,092 training questions).
- The checker is trained with easy negatives and does not verify exact facts.
- ROUGE and BLEU reward overlap with one valid wording, not correctness, so we add the reference-free metrics and the human evaluation.
