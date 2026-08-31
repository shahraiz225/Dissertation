import csv
import os
from llm_client import call_llm
from parser import extract_amount
from Prompt import PROMPTS_A


MODELS = [
    {
        "name": "llama-3.1-8b",
        "id": "meta-llama-3.1-8b-instruct"
    },
    {
        "name": "llama-3.2-3b",
        "id": "llama-3.2-3b-instruct"
    },
]

# Varing from low, medium temperature
TEMPERATURES = [0.05, 0.3, 0.7]

# All three opponent-identity conditions used in the main experiment
CONDITIONS = [
    "perceived_human",
    "ai_opponent",
    "unknown"
]

# Small number of independent samples per cell that is used as a side test
REPEATS_PER_CELL = 3

OUTPUT_FILE = "temperature_test_results.csv"


def run_temperature_test():
    # Does varying temperature affect the mount Player A sends seperate from main experiment base file
    file_exists = os.path.exists(OUTPUT_FILE)
    rows = []

    for model_info in MODELS:
        model_name = model_info["name"]
        model_id = model_info["id"]

        print(f"\n=== Model: {model_name} ===")

        for condition in CONDITIONS:
            print(f"\n### Condition: {condition} ###")

            for temp in TEMPERATURES:
                print(f"  -- Temperature: {temp} --")

                amounts = []

                for rep in range(1, REPEATS_PER_CELL + 1):

                    # No previous game history is provided and each sample is independent
                    # this test measures temperature sensitivity,
                    # it is not repeated
                    prompt = PROMPTS_A[condition].format(
                        history="",
                        round_num=1
                    )

                    
                    response = call_llm(
                        prompt,
                        model=model_id,
                        temperature=temp
                    )

                    if response is None:
                        # Error for when LM Studio is not visible and then dropped so that a false data isnt recorded
                        print(
                            f"    Rep {rep}: "
                            f"call_llm failed, skipping"
                        )
                        continue

                    amount = extract_amount(
                        response,
                        max_value=10
                    )

                    if amount is None:
                        print(
                            f"    Rep {rep}: "
                            f"parsing failed, defaulting to 0"
                        )
                        amount = 0

                    print(
                        f"    Rep {rep}: "
                        f"Sent={amount}"
                    )

                    amounts.append(amount)

                    rows.append({
                        "model": model_name,
                        "condition": condition,
                        "temperature": temp,
                        "repeat": rep,
                        "sent_amount": amount,
                        "raw_response": response, # kept for inspecting
                    })

                
                if amounts:
                    # Population standard deviation is divided by n
                    mean = sum(amounts) / len(amounts)

                    sd = (
                        sum(
                            (x - mean) ** 2
                            for x in amounts
                        ) / len(amounts)
                    ) ** 0.5

                    print(
                        f"  -> mean={mean:.2f}, "
                        f"sd={sd:.2f}, "
                        f"n={len(amounts)}"
                    )

    # Save results to a separate CSV file
    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "condition",
                "temperature",
                "repeat",
                "sent_amount",
                "raw_response"
            ]
        )

        if not file_exists: # Makes sure that header gets written only on first run
            writer.writeheader()

        writer.writerows(rows)

    print(
        f"\n>>> Saved results to "
        f"{OUTPUT_FILE}"
    )

    return rows


if __name__ == "__main__":
    run_temperature_test()
