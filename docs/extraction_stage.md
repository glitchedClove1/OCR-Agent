# The extraction stage, explained

`docs/eval_harness.md` covers reading the photo (OCR). This document covers what happens next: turning
the OCR text into receipt data, and how we measure it. Decision numbers refer to the table in `CLAUDE.md`.

## 1. The pipeline in one picture

```
photo ──► PaddleOCR (mobile) ──► text lines, top to bottom ──► LLM (qwen3:4b via Ollama) ──► JSON
                                                                    ▲                       │
                                                                    └── retry with errors ◄─┤ Python checks
                                                                                            ▼    the arithmetic
                                                                                         final JSON
```

1. **OCR** finds the text on the photo and returns lines in reading order. Tilted photos are corrected
   first (#27).
2. **The LLM** gets a system prompt (the instructions), two worked examples, and the OCR text. It must
   answer in a fixed JSON shape (`ReceiptData` in `ocr_agent/schema.py`). Ollama enforces that shape,
   which is called *structured output* (#48).
3. **Python checks the arithmetic** (`check_receipt` in `ocr_agent/extract.py`):
   - Do the item prices add up to the subtotal or total?
   - Is subtotal + tax + service − discount = total?
   - Is cash − total = change?

   A 1 % tolerance allows for shop rounding.
4. **If a check fails**, the errors go back to the model ("the item prices add up to 45,000 but subtotal
   is 50,000…"), and it answers again, at most 2 more times (#40). If it still fails, the answer is
   kept, but `checks_passed` is false, which means a human should look at it.

## 2. The prompt, piece by piece

The final prompt is **v1 + EX + F2 + F6 + F8 + F9**. Each piece earned its place in a measured
experiment on the validation split:

| Piece | What it says | Why it's there |
|---|---|---|
| v1 | the base instructions: which fields, whole numbers, never invent amounts | #45 |
| **EX** | two solved training receipts shown as earlier conversation turns | the biggest single improvement for the small model: discount 65 → 92 % (#54, #55) |
| F2 | "tax is often labelled PB1, Pajak or PPN" | Indonesian restaurant tax: tax 78 → 93 % (#53) |
| F6 | common labels per amount; drop 2 decimals | tax/subtotal +3 on qwen3:4b (#61) |
| F8 | price = line total; split a count glued to the name | item F1 +0.03 (#61) |
| F9 | toppings/options belong to their item | item F1 +0.02 (#61) |

Tried and rejected (each measured): removing the example (F1), "a % is a rate" (F3), a not-an-item list
(F4), a retry hint (F5), "0 is 0" (F7), and a full rewrite (v2), which made the model leave everything
empty.

**Why worked examples beat rules.** Small models copy what they see much better than they follow
abstract instructions. A rule like "don't invent a discount" helped less than *showing* a receipt where
the discount is correctly `null`.

## 3. The model choice

| Model | Size | Result | Why (not) |
|---|---|---|---|
| llama3.2:3b | 3B | total 59 % | worse than qwen at JSON (#50) |
| qwen3:1.7b | 1.7B | total 86 %, brittle | one sentence in the prompt moved fields by ±10 points |
| **qwen3:4b** | 4B | **total 96 %** | chosen (#57): the largest model that fits the 4 GB laptop GPU |

"Thinking" mode (the model reasons before answering) was 21× slower *and* less accurate here (#49), so
it's off.

**Speed trick (#58):** by default Ollama put only 67 % of qwen3:4b on the GPU. The option `num_gpu=99`
forces all of it on, which made it 2.6× faster (21 s → 7–8 s per receipt) with the same accuracy.

## 4. How extraction is scored (`ocr_agent/fields.py`)

- **Amounts** (total, subtotal, tax, service, discount, cash, change): right or wrong per receipt.
  - "45.500", "45,500" and "Rp 45.500" are all 45500.
  - If the receipt doesn't print an amount, the right answer is null. Inventing one counts as a mistake (#43).
  - Accuracy = the share of the 100 receipts where that field is right.
- **Items:** a predicted item is correct if its name is ≥ 80 % similar to a real item (typos allowed)
  *and* the count and price are exactly right (#44). From that:
  - **Precision** = how many listed items are real.
  - **Recall** = how many real items were found.
  - **F1** combines the two.
- **Item F1 (subs neutral)** (#60): CORD stores toppings ("+ extra cheese") inside their main item. If the
  model lists a topping as its own line, the official F1 counts it as a wrong extra item. The
  subs-neutral F1 doesn't count it either way. Both numbers are reported, and the official one is the
  plain F1.

## 5. Fair testing

- **Train** (800 receipts): only used to pick the two worked examples.
- **Validation** (100): used for every comparison and every tuning decision.
- **Test** (100): used **once**, at the very end, with the frozen settings (`scripts/endtoend_run.py`, formerly `final_test_run.py`).
  Because nothing was tuned on it, its score is the honest estimate of how the system does on new
  receipts.

## 6. Commands

```
# production: photos in, JSON out
python -m ocr_agent extract photo.jpg --out result.json [--ocr-device cpu]

# experiment: one prompt/model on the saved validation OCR
python -m ocr_agent agent-eval --ocr-run results/runs/20261205-1858_validation_mobile_box_thresh-0.4 \
    --model qwen3:4b --think false --fixes EX,F2,F6,F8,F9 --opt num_gpu=99

# compare runs (first = baseline), errors of one run
python scripts/compare_extraction.py results/runs/<A> results/runs/<B>
python scripts/error_report.py results/runs/<run>
python scripts/item_errors.py results/runs/<run>

# start or stop the Ollama server (models on C:)
.\scripts\start_ollama.ps1        .\scripts\start_ollama.ps1 -Stop
```
