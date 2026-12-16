# The agent upgrades: P1 snap and the tool-calling agent (version B)

Plain-language explainer for decisions #64 and #66. Code: `ocr_agent/postprocess.py`, `ocr_agent/agent.py`.

## 1. P1: fixing "9.500,00" read as 950 000

**The problem.** Some shops print amounts European-style with cents: `9.500,00` means nine thousand five
hundred. The language model often glued all the digits together and answered 950 000, which is 100× too big.
The prompt already said "drop 2 decimals", but a small model doesn't always follow that.

**The fix is plain Python, not more prompt text.** After the model answers, we look at every amount it gave:

- if that number is printed on the receipt, it's left alone;
- if it is *not* printed, but the same number ÷ 100 *is* printed in an unmistakable "with cents" format
  (`9.500,00`, `1,234.50`, `46636.00`), we replace it with the printed number.

**Why so strict.** A first, looser version also fixed cases like `15,00`. That turned out to be harmful: on
receipt #85 the OCR had dropped a zero from `15,000`, so "fixing" 1500 to 15 made things worse. Requiring a
thousands group or 4+ digits before the cents avoids that.

**Evidence.** The validation split has no such receipts, so the rule never fires there: no gain, no harm. To
measure it without touching the test split, we ran it on the 43 **train** receipts whose total is printed with
cents:

| | without P1 | with P1 |
|---|---|---|
| total correct | 86 % | **95 %** |
| subtotal | 81 % | 86 % |
| cash / change | 70 / 79 % | 72 / 81 % |
| everything else | same | same |

## 2. Version B: the model can look at the photo again

**Version A** (what ran until now): the model reads the OCR text and answers. Python checks the arithmetic.
If it doesn't add up, we tell the model what's wrong and it tries again, but it can only look at the **same
text**. If the OCR misread the total, no number of retries will fix it.

**Version B** keeps A's first step exactly. Only when the checks fail does it give the model **tools**:

- `reread_lines(first, last)`: cut those lines out of the *photo*, enlarge them 2×, and run OCR again.
  Small or faint print is often read correctly the second time.
- `calculate("13636 + 1364")`: exact arithmetic, because small models add badly.

The model decides which lines to re-read (it sees the OCR text with line numbers), reads the results, and then
gives a corrected answer, which is checked again. It gets at most 4 tool calls per round and 2 rounds, the
same budget as A's 2 retries.

**Real example (validation receipt #85).** The OCR read `Total: 15,00` (a zero lost), so A answered 1500, and
the checks failed (13 636 + 1 364 = 15 000, not 1500). B called `reread_lines(5, 7)`, got back
`Total: 15,000`, answered 15 000, and the checks passed.

**Status (17 Dec):** first version failed (with tools on, the model wrote long free text and invented receipts); fixed in v2 (300-token cap, free text dropped, Python re-reads the amount lines if the model calls no tool). On the 9 hardest validation receipts v2 is about even with A on fields (58 vs 59 of 63) and passes the checks on 3 vs 0, but the model never called a tool itself. Not adopted yet: see docs/session_report_2026-12-17.md section 5.
