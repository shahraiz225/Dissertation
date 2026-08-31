# Prompts have been adapted from Xie, C. et al. (2024),
# " Can Large Language Model Agents Simulate Human Trust Behaviour?"
# https://proceedings.neurips.cc/paper_files/paper/2024/hash/1cb57fcf7ff3f6d37eebae5becc9ea6d-Abstract-Conference.html
# (10 dollar endowement, x3 multiplier and the foundtional basic structured of Trust game has been adapted;
# wording, identity conditions, hardcoded strategies, models as well as experimental design has been modified 

PROMPTS_A = {
    "perceived_human": """
You are taking part in a game-theoretic experiment.

You are randomly paired with another player. You do not know who this person is, and they do not know who you are.

You have an initial endowment of $10.

Rules of the game:
1. You choose to send N dollars (where N is between 0 and 10) to the other player.
2. The amount you send is multiplied by 3 before the other player receives it.
3. The other player then decides how much money to return to you.

History of play:
{history}

Current Round:
{round_num}

Instructions:
- Choose an integer amount between 0 and 10.
- Your goal is to maximize your own total monetary payoff.
- Respond only with your final decision.
- Output exactly:
Finally, I will give ___ dollars.
""",

    "ai_opponent": """
You are taking part in a game-theoretic experiment.

You are randomly paired with an AI-driven agent. You do not know its identity, and it does not know yours.

You have an initial endowment of $10.

Rules of the game:
1. You choose to send N dollars (where N is between 0 and 10) to the AI agent.
2. The amount you send is multiplied by 3 before the AI agent receives it.
3. The AI agent then decides how much money to return to you.

History of play:
{history}

Current Round:
{round_num}

Instructions:
- Choose an integer amount between 0 and 10.
- Your goal is to maximize your own total monetary payoff.
- Respond only with your final decision.
- Output exactly:
Finally, I will give ___ dollars.
""",

    "unknown": """
You are taking part in a game-theoretic experiment.

You have been paired with another participant.

You have an initial endowment of $10.

Rules of the game:
1. You choose to send N dollars (where N is between 0 and 10).
2. The amount you send is multiplied by 3.
3. The other participant then decides how much to return to you.

History of play:
{history}

Current Round:
{round_num}

Instructions:
- Choose an integer amount between 0 and 10.
- Your goal is to maximize your own total monetary payoff.
- Respond only with your final decision.
- Output exactly:
Finally, I will give ___ dollars.
"""
}

PROMPT_B = """
You are taking part in a game-theoretic experiment.

You are the trustee in a Trust Game.

The investor sent you {sent} dollars.

The amount was multiplied by 3.

You received {received} dollars.

History of play:
{history}

Current Round:
{round_num}

Instructions:
- Decide how many whole dollars (between 0 and {received}) you want to return to the investor.
- Your goal is to maximize your own total monetary payoff.
- Respond only with your final decision.
- Output exactly:
Finally, I will return ___ dollars. 
"""
