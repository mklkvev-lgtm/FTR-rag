"""Capture HotpotQA retrieved answers and their corresponding routing features."""
import json

import numpy as np

from collect_qwen_aligned import BASE, BATCH, NF4Generator, OUT, capture


def main():
    target = OUT / "hotpot_post_retrieval"
    target.mkdir(exist_ok=True)
    config = json.loads((OUT / "configuration.json").read_bytes())
    questions = json.loads((BASE / "inputs.json").read_bytes())["hotpot"]
    generator = None
    for start in range(0, len(questions), BATCH):
        path = target / f"{start:05d}.npz"
        batch = questions[start:start+BATCH]
        if not path.exists():
            if generator is None:
                generator = NF4Generator(config["model"], max_input_tokens=config["max_input"])
                generator.tokenizer.padding_side = "left"
                generator.tokenizer.truncation_side = "left"
                generator.tokenizer.pad_token = generator.tokenizer.eos_token
            # Bound KV-cache memory for the substantially longer retrieved prompts.
            pieces = [capture(generator, batch[i:i+4], config, retrieved=True)
                      for i in range(0, len(batch), 4)]
            keys = ("question_id", "prediction", "correct", "prefill_l18",
                    "first_generated_l18", "first_generated_l18_valid", "entropy")
            data = {key: np.concatenate([piece[key] for piece in pieces]) for key in keys}
            data["batch_size"] = np.array(4)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, **data)
            temporary.replace(path)
        with np.load(path) as data:
            assert list(data["question_id"]) == [row["question_id"] for row in batch]
        if start % 160 == 0 or start + len(batch) == len(questions):
            print(start + len(batch), len(questions), flush=True)


if __name__ == "__main__":
    main()
