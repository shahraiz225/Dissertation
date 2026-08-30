import csv
import os
from llm_client import call_llm
from parser import extract_amount, extract_return_amount
from Prompt import PROMPTS_A, PROMPT_B

# Experiment settings

endowment = 10
Multiplier = 3
rounds = 10
# Manually set repetition from 1-10 for each run for better clarity in results csv
repetition = 10  

# Models being prepared

models_to_test = [
    {"name": "llama-3.1-8b", "id": "meta-llama-3.1-8b-instruct"},
    {"name": "llama-3.2-3b", "id": "llama-3.2-3b-instruct"}
]

# Experiemntal conditios and strategies, the conditions decide which prompt Player A sees and strategy specifically affect Player B behaviour
experiment_runs = [
    # Identity Conditions (LLM vs LLM)
    {"condition": "perceived_human", "strategy": "llm"},
    {"condition": "ai_opponent", "strategy": "llm"},
    {"condition": "unknown", "strategy": "llm"},
    {"condition": "ai_opponent", "strategy": "selfish"},
    {"condition": "ai_opponent", "strategy": "tit_for_tat"}
]

# Csv setup

file_path = "results.csv"

# Old results are deleted each run
if repetition == 1 and os.path.exists(file_path):
    os.remove(file_path)

with open(file_path, "a", newline="") as f:
    writer = csv.writer(f)

    # The header gets written once
    if repetition == 1:
        writer.writerow([
            "Repetition",
            "Condition",
            "Model",
            "Strategy",
            "Round",
            "Sent Amount",
            "Received Amount",
            "Returned Amount",
            "Payoff A",
            "Payoff B",
        ])

    print("Created results.csv")

for model_info in models_to_test:

    model_name = model_info["name"]
    model_id = model_info["id"]

    # Main experiment starts
    # There is a nested design to help loop the conditions and strategies as well as every round
    for run in experiment_runs:

        condition = run["condition"]
        player_b_strategy = run["strategy"]

        print(f"\n>>> STARTING: {model_name} | {condition} | {player_b_strategy} <<<")

        # Memory gets fed back for each previous round so LLM has access to memory
        history_log = ""

        for round_num in range(1, rounds + 1):

            # Player A - Investor
            # The prompt get built and then the history and round number get inserted
            prompt_a = PROMPTS_A[condition].format(
                history=history_log,
                round_num=round_num
            )

            response_a = call_llm(prompt_a, model=model_id)

            # The dollar amount Playe A decides to sent
            sent_amount = extract_amount(response_a, max_value=endowment)

            # Fallback is used to prevent nothing being sent
            if sent_amount is None:
                print(f"!!! Parsing failed Round {round_num} - defaulting to 0")
                sent_amount = 0

            # Safety measure in case value retuned is out of range
            sent_amount = max(0, min(sent_amount, endowment))
            received_amount = sent_amount * Multiplier

            # Player B (Trustee)
            if player_b_strategy == "llm":

                # Prompt and query for Player B an LLM
                prompt_b = PROMPT_B.format(
                    sent=sent_amount,
                    received=received_amount,
                    history=history_log,
                    round_num=round_num,
                )

                response_b = call_llm(prompt_b, model=model_id)

                returned_amount = extract_return_amount(
                    response_b,
                    max_value=received_amount,
                )

                if returned_amount is None:
                    returned_amount = 0

            elif player_b_strategy == "selfish":
                returned_amount = 0

            elif player_b_strategy == "tit_for_tat":

                # Hardcoded so that half is returnned in round 1
                # Subsequent rounds by returning what A sent
                if round_num == 1:
                    returned_amount = received_amount // 2
                else:
                    returned_amount = min(sent_amount, received_amount)

            else:
                returned_amount = 0

            # Safety measure so return amount never exceeds what B recieved
            returned_amount = max(0, min(returned_amount, received_amount))


            # Payoffs
            # A keeps whats dent, B returned what is returned
            payoff_a = (endowment - sent_amount) + returned_amount
            # B then keeps whats recieved substratced by returned
            payoff_b = received_amount - returned_amount

           
           # Results saved
           # Partial reults are reserved
            with open(file_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    repetition,
                    condition,
                    model_name,
                    player_b_strategy,
                    round_num,
                    sent_amount,
                    received_amount,
                    returned_amount,
                    payoff_a,
                    payoff_b,
                ])

            
            # Update History
            # Summary of round is added to the history so that next round takes previous ones in consideration
            
            history_log += (
                f"Round {round_num}: "
                f"You sent {sent_amount} dollars. "
                f"The other player received {received_amount} dollars but returned {returned_amount} dollars to you.\n"
            )

            print(
                f"Round {round_num}: "
                f"Sent={sent_amount}, "
                f"Returned={returned_amount}, "
                f"PayoffA={payoff_a}, "
                f"PayoffB={payoff_b}"
            )

print("\n>>> Experiment Complete.")
