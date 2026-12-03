"""Collect Llama direct-answer features for the cross-model AUROC experiments."""
import argparse
import json

import numpy as np

from collect_qwen_aligned import BASE, BATCH, NF4Generator, OUT, capture, save

DOMAINS = ("hotpot", "retrievalqa", "nq", "squad", "triviaqa")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domains", nargs="*", choices=DOMAINS, default=None)
    args = parser.parse_args()
    root = OUT / "llama_transfer"
    root.mkdir(exist_ok=True)
    config = json.loads((OUT / "configuration.json").read_bytes())
    config["model"] = r"D:\python_project\modules\models\generation\transformers\Llama-3.1-8B-Instruct"
    config["layer"] = 20
    save(root / "configuration.json", config)
    inputs = json.loads((BASE / "inputs.json").read_bytes())
    generator = None
    for domain in args.domains or DOMAINS:
        target = root / domain
        target.mkdir(exist_ok=True)
        questions = inputs[domain]
        for start in range(0, len(questions), BATCH):
            batch = questions[start:start+BATCH]
            path = target / f"{start:05d}.npz"
            if not path.exists():
                if generator is None:
                    generator = NF4Generator(config["model"], max_input_tokens=config["max_input"])
                    generator.tokenizer.padding_side = "left"
                    generator.tokenizer.truncation_side = "left"
                    if generator.tokenizer.pad_token is None:
                        generator.tokenizer.pad_token = generator.tokenizer.eos_token
                data = capture(generator, batch, config, layer=config["layer"])
                keys = ("question_id", "prediction", "correct", "entropy", "first_generated_l18",
                        "first_generated_l18_valid")
                data = {key.replace("l18", "l20"): data[key] for key in keys}
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez(stream, **data)
                temporary.replace(path)
            with np.load(path) as data:
                assert list(data["question_id"]) == [row["question_id"] for row in batch]
            if start % 160 == 0 or start + len(batch) == len(questions):
                print(domain, start + len(batch), len(questions), flush=True)


if __name__ == "__main__":
    main()
