"""Study mode without a model: sentence selection, filters, de-duplication.

    python tests/smoke_study.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qforge import study  # noqa: E402

# a short biology chapter with filler sentences, a question, numbers, a date and a name
CHAPTER = (
    "In this chapter we will see how cells produce energy. "
    "Cellular respiration is defined as the process by which cells break down glucose to release energy. "
    "It happens in the mitochondria, which are often called the powerhouse of the cell. "
    "The process produces about 36 molecules of ATP for each molecule of glucose. "
    "See Figure 2 for a summary. "
    "Oxygen is needed because it accepts the electrons at the end of the electron transport chain. "
    "Without oxygen, cells switch to fermentation, which produces only 2 ATP. "
    "In 1937, Hans Krebs described the citric acid cycle. "
    "This cycle takes place in the matrix of the mitochondria. "
    "What do you think happens during exercise?"
)

# sentence selection skips filler and questions, keeps definitions / numbers / dates
assert study.sentence_value("In this chapter we will see how cells produce energy.") == 0
assert study.sentence_value("See Figure 2 for a summary.") == 0
assert study.sentence_value("What do you think happens during exercise?") == 0
assert study.sentence_value("Cellular respiration is defined as the process by which cells break down glucose.") > 1.2
spans, chosen = study.pick_sentences(CHAPTER, 3)
picked = [CHAPTER[spans[i][0]:spans[i][1]] for i in chosen]
print("picked:", *picked, sep="\n  ")
assert len(chosen) == 6 and chosen == sorted(chosen)
assert not any(p.startswith(("In this chapter", "See Figure", "What do")) for p in picked)

# filters
w = CHAPTER
s = "In 1937, Hans Krebs described the citric acid cycle."
assert study.reject_reason("Who described the citric acid cycle in 1937?", "Hans Krebs", w, s) is None
assert study.reject_reason("Who described the citric acid cycle?", "", w, s) == "no answer"
assert study.reject_reason("Hans Krebs described what", "the citric acid cycle", w, s) == "not a question"
assert study.reject_reason("Who described the cycle?", "Albert Einstein", w, s) == "answer not in the text"
assert study.reject_reason("What did Hans Krebs describe in 1937?", "Hans Krebs", w, s) == "gives its answer away"


# full pipeline with a fake generator and checker
def fake_candidates(inputs):
    out = []
    for x in inputs:
        sent = x.split("<hl>")[1].strip()
        word = [t for t in sent.split() if len(t) > 6][0].strip(",.")
        q = sent.rstrip(".").replace(word, "what", 1) + "?"      # sentence turned into a question
        out.append([(q, word),
                    ("Which term appears in this sentence?", word),  # vague: about no sentence
                    ("Nothing here", "")])
    return out


kept, allc = study.study_questions(CHAPTER, 3, fake_candidates, lambda qs, ws: [0.9] * len(qs))
print("kept:", *[(k["question"], k["answer"]) for k in kept], sep="\n  ")
assert 1 <= len(kept) <= 3
assert len({k["answer"].lower() for k in kept}) == len(kept)        # no duplicate answers
assert all(k["reason"] == "kept" for k in kept)
assert any(c["reason"] == "no answer" for c in allc)
assert [k["position"] for k in kept] == sorted(k["position"] for k in kept)

# --- slide-style PDF pages are cleaned into sentences
slide = ("P A R T  1  ·  W H Y  I T  W O R K S\nThe principle of locality\nChapter 5 · The memory hierarchy {n}\n"
         "The principle of locality states that programs access a small portion of their \naddress space at any time.\n"
         "• Most programs contain loops, so the same data is accessed repeatedly\n{n}")
others = [f"Topic {w} is explained on this page with an example.\nChapter 5 · The memory hierarchy {i}\n{i}"
          for i, w in zip(range(3, 7), ["alpha", "beta", "gamma", "delta"])]
clean = study.text_from_pages([slide.format(n=2)] + others)
lines = clean.splitlines()
assert "The principle of locality states that programs access a small portion of their address space at any time." in lines
assert "Most programs contain loops, so the same data is accessed repeatedly." in lines
assert not any("Chapter 5" in l or "P A R T" in l or l == "The principle of locality." for l in lines), lines
assert study.sentence_value("22 10110 miss (10110 mod 8) = 110 and more.") == 0      # table row
assert study.reject_reason("What is the name of this cache structure?", "direct mapped",
                           "This cache structure is called direct mapped.", "This cache structure is called direct mapped.")
assert study.reject_reason("How many bytes does a miss bring in?", "useful",
                           "One miss brings in sixteen useful bytes.", "One miss brings in sixteen useful bytes.")
assert study.answer_fits("How many bytes does a miss bring in?", "sixteen")
# key terms: a word repeated across the chapter beats a one-off detail
_ch = ("A cache stores recent data close to the processor. A cache miss forces a slow memory access. "
       "The cache is organised in lines of sixteen bytes. The building was painted green in 1990.")
_k = study.key_terms(_ch)
assert study.answer_keyness("cache", _k) > study.answer_keyness("green", _k)
assert study.keyness("A cache miss forces a slow memory access.", _k) > study.keyness("The building was painted green in 1990.", _k)
assert study.reject_reason("How do we write the block back to memory?", "first",
    "We must first write the block back to memory.", "We must first write the block back to memory.") == "answer is a filler word"
print("smoke_study OK")
