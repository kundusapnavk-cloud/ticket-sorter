# Ticket sorter: LoRA vs QLoRA

A small language model, fine-tuned to turn a customer message into JSON with a category and an urgency level. I trained it once with LoRA and once with QLoRA on a free Colab GPU, then compared both with the original model.

- `category`: `billing`, `technical`, `delivery`, `account`, `other`
- `urgency`: `low`, `medium`, `high`

## Before and after

Message from the test set: `Sorting by "newest" shows things from 2019 first.`

| Model | Output |
|---|---|
| Original | `{"category": "technical", "urgency": "low"}` |
| LoRA | `{"category": "technical", "urgency": "medium"}` |
| QLoRA | `{"category": "technical", "urgency": "medium"}` |

The correct label is `technical`, `medium`, because one feature is broken but the site still works.

## Results

Tested on 40 messages that were not used for training. All runs used a Tesla T4.

| | Original | LoRA | QLoRA |
|---|---|---|---|
| Valid JSON | 100% | 100% | 100% |
| Category correct | 72.5% | 92.5% | 90.0% |
| Urgency correct | 67.5% | 97.5% | 92.5% |
| Both correct | 50.0% (20 of 40) | 90.0% (36 of 40) | 85.0% (34 of 40) |
| Peak GPU memory in training | n/a | 3.32 GB | 1.58 GB |
| Training time | n/a | 2.04 min | 2.29 min |

What this shows:

- Fine-tuning helped a lot. All three models got the same written rules, so the gain comes from training.
- The original model already wrote valid JSON every time. Its main weakness was `medium` urgency, where it got 3 of 15 right. LoRA got all 15 and QLoRA got 14.
- LoRA beat QLoRA by 2 messages out of 40. That is too small a gap to say LoRA is more accurate.
- QLoRA used about half the memory and took about 15 seconds longer to train.
- Training also caused 2 new mistakes. Both fine-tuned models got wrong two messages that the original got right.

Every answer from every model is in `results/results.json`.

## LoRA vs QLoRA in plain words

Training all 1.5 billion numbers in the model would need much more memory. **LoRA** freezes the model and trains small extra layers next to it, about 4.4 million numbers here.

**QLoRA** does the same, but first squeezes the frozen model from 16-bit to 4-bit numbers. That saves memory, at the cost of some precision. The extra layers are not squeezed.

Both runs used the same data, seed (42), rank (16), alpha (32), learning rate (2e-4), batch size (4) and number of epochs (3).

## How to run it

1. Open `notebooks/ticket_sorter.ipynb` in Google Colab and choose a T4 GPU under **Runtime > Change runtime type**.
2. Click **Runtime > Run all** and upload `data/train.jsonl` and `data/test.jsonl` when asked.
3. Click **Runtime > Restart session**, change `RUN_MODE` to `lora`, and run all again. Then do the same with `qlora`.

To check the data (needs only Python):

```
python scripts/check_data.py
```

## Limitations

- The 200 messages are fictional and AI-generated, labels included. Real customer messages are messier, so expect lower scores on them.
- The test set is small. One message is worth 2.5 points.
- The training and test messages come from the same source, which makes the test easier than real use.
- Each method was trained once, with one seed. Another seed could change the order of LoRA and QLoRA.
- Some labels are judgement calls. The rules are in `LABELING.md`.

## Links

- Base model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- Trained adapter: [Sapna-vk/ticket-sorter-lora](https://huggingface.co/Sapna-vk/ticket-sorter-lora)
