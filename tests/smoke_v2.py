"""Fast checks of the model-v2 code: answer positions, overlap filter, Arabic comparison, limits, choice rules."""
import sys
from pathlib import Path

sys.argv = ["improve.py", "data", "--dry"]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("src", "scripts")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import improve  # noqa: E402
from qforge import answer_match as M  # noqa: E402
from qforge import data_v2 as D  # noqa: E402

# positions: one character too far is repaired, a missing answer is refused
assert D.align("abc def ghi", "def", 5) == 4 and D.align("abc def ghi", "def", 4) == 4 and D.align("abc", "zzz", 0) == -1
# overlap: same title (URL spelling), copied text, and the other paragraphs of an article with copied text
held = pd.DataFrame(dict(title=["Mont Blanc"], context=["one two three four five six seven eight nine ten"]))
new = pd.DataFrame(dict(title=["Mont_Blanc", "B", "B", "C"],
                        context=["x", "zero one two three four five six seven eight", "another paragraph", "clean text"]))
kept, dropped = D.drop_overlap(new, held)
assert list(kept.title) == ["C"] and dropped == 3
# Arabic: the same word with and / to the / the glued on; different words stay different; French is unchanged
assert M.agree("وللجاذبية", "الجاذبية", "ar") and M.agree("والقاهرة", "القاهره", "ar") and M.agree("١٩٢٠", "1920", "ar")
assert not M.agree("القاهرة", "بيروت", "ar") and not M.agree("Paris", "Lyon", "fr") and M.agree("la ville de Paris", "Paris", "fr")
# limit: 1 right answer of 10 is read wrongly with confidence 0.5 -> the limit must go above 0.5
rows = [dict(title=str(i), conf=0.9, gold=True, wrong=[False]) for i in range(9)] + [dict(title="z", conf=0.5, gold=False, wrong=[True])]
assert 0.5 < M.pick_limit(rows) <= 0.52 and M.rates(rows, 0.52) == (0.0, 0.9)


# generator rule: a better model wins; clearly worse in Arabic or less grounded -> the old one stays
def diff(name, ar_high=0.05, grounded=0.0, overall=0.02):
    r = [dict(system=name, lang=l, metric=m, diff=0.0, low=-0.05, high=0.05) for l in ["all", "en", "fr", "ar"] for m in ["rougeL", "answer_grounded", "well_formed"]]
    d = pd.DataFrame(r).set_index(["lang", "metric"])
    d.loc[("all", "rougeL"), "diff"] = overall; d.loc[("ar", "rougeL"), "high"] = ar_high; d.loc[("all", "answer_grounded"), "diff"] = grounded
    return d.reset_index()


table = pd.DataFrame(dict(system=["multi_r4", "A", "B"], lang="all", rougeL=[.32, .34, .35]))
pick = lambda *d: improve.choose_generator(table, pd.concat(d))["chosen"]
assert pick(diff("A"), diff("B")) == "B" and pick(diff("A"), diff("B", ar_high=-0.01)) == "A"
assert pick(diff("A", grounded=-0.03), diff("B", overall=-0.01)) == "multi_r4"


# check rule: French + Arabic decide, but English may not lose more than 3 points
def checks(rejected=0.02, **v):
    return pd.DataFrame([dict(version=k.replace("_", " "), lang=l, wrong_caught=x, right_rejected=rejected) for k, t in v.items() for l, x in zip(["en", "fr", "ar"], t)])


assert improve.choose_check(checks(online_now=(.48, .3, .2), a=(.47, .4, .3), b=(.40, .6, .6))) == "a"
assert improve.choose_check(checks(online_now=(.48, .3, .2), a=(.5, .2, .2))) == "online now"
assert improve.choose_check(checks(rejected=0.08, online_now=(.48, .3, .2), a=(.5, .5, .5))) == "online now"

# watching the languages: a flat reader scores 1 (random guess) and is refused, a sure and right one scores about 0
class Fake:
    def predict(self, x, **_):
        logits = np.where(x["window_mask"] > 0, 0.0, -1e4)
        logits[:2, 3] = 50.0                      # en and fr point at the right token, ar is flat
        return [logits, logits]


mask = np.zeros((3, 10)); mask[:, 2:8] = 1
ratio = improve.language_losses(Fake(), {"window_mask": mask}, np.full((3, 2), 3), ["en", "fr", "ar"])
assert ratio["en"] < 0.01 and ratio["fr"] < 0.01 and abs(ratio["ar"] - 1) < 1e-6
assert improve.not_learning(ratio) == ["ar"] and improve.not_learning(dict(en=0.4, fr=float("nan"))) == ["fr"]
print("smoke_v2 OK")
