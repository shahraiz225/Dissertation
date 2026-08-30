# Trust Game:Measuring Trust using opponent identity and model size

In this dissertation Python language along with LM studio was used as a way to run multiple trust game rounds using Llama 3.1 8B and Llama 3.2 3B. 
Oppoent identities such as percieved human, AI and unknown along with hardcoded strategies like selfish and tit for tat were used.
The third party libraries that were used **requests**, **pandas**, **numpy**, **scipy**, **statsmodels** and **matplotlib**. 

The design of the prompt was used and adapted from Xie et al. (2024), Can Language Model Simulate Human Trust Behaviour? The ten dollar endowment, times
3 multiplier as well as the structure were the trust game were based on this. The models, temperature, identity conditions as well as stategies and the repeated rounds were kept different for this project. 

Python 3.9 plus has to be installed as well as LM Studio and the Llama models.
The dependencies that need to be installed are pip install requests numpy scipy statsmodels matplotlib 

The LM studio is used as the server and a replacement for local ap by running the two open source models directly using it for the python experiment.
Firstly you have to install LM studio and then download Llama 3.1 8B and Llama 3.2 3B, both models have to be loaded
and then the server has to be started before running python Base.py file. 

## How to run code
First follow instruction above on how to download and set up the models, server as wel as LM Studio. Open python Base.py file and run it, the temperature test runs by running  python test.py and the analysis file runs with python analysis.py file.
Base.py runs the Trust game, Prompt.py contains the prompts, llm_client.py connects to LM Studio, parser.py is used to extract the decisions, analysis.py is used to
create the perform the statistical analysis as well as greating graphs and finally the results are saved to results.csv. Running test.py the results are
saved with temperature_test_results.

The Specific Trust game prompts that have been used in python Prompt.py have been adapted and/or paraphrased from Xie, C. et al. (2024), Can Large Language Models Agents Simulate Human Trust Behaviour? The Prompt file has been commented for the information neccessary.


## Datasets

There are no datasets used as inputs, the datasets produced are results.csv and temperature_test_results.csv. To produce Base.py the instruction are provided above in "How to run code" and it is not included since its a large file. To create temperature_test_results.csv python test.py has to be run and the dataset is not included because of file size. "graph_rq1_identity.png" to graph_rq4-strategies.png" will be included and by running python analysis.py they can be created from results.csv.

## Graphs

### RQ1 — Opponent Identity
![RQ1: Mean Sent Amount by Opponent Identity](graph_rq1_identity.png)

### RQ2 — Model Size
![RQ2: Trust Behaviour by Model Size](graph_rq2_modelsize.png)

### RQ3 — Trust Evolution
![RQ3: Trust Evolution Across Rounds](graph_rq3_evolution.png)

### RQ4 — Strategy Adaptation
![RQ4: Trust Adaptation Against Hardcoded Strategies](graph_rq4_strategies.png)

