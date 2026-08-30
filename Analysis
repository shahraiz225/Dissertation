import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# Loading and Cleaning Data 

df = pd.read_csv('results.csv')

# Help drop any duplicate rows
df = df[df['Sent Amount'] != 'Sent Amount']

# Makes sure key columns remain numeric
df['Sent Amount'] = pd.to_numeric(df['Sent Amount'], errors='coerce')
df['Round'] = pd.to_numeric(df['Round'], errors='coerce')
df['Repetition'] = pd.to_numeric(df['Repetition'], errors='coerce')
df = df.dropna(subset=['Sent Amount'])

# Subset for RQ1 - RQ3 where Player B was an LLM
llm_df = df[df['Strategy'] == 'llm'].copy()


print("=" * 60)
print("DATASET SUMMARY")
print("=" * 60)
print(f"Total rows: {len(df)}")
print(f"Repetitions: {int(df['Repetition'].max())}")
print(f"Rounds per game: {int(df['Round'].max())}")
print(f"Models: {df['Model'].unique().tolist()}")
print(f"Conditions: {df['Condition'].unique().tolist()}")
print(f"Strategies: {df['Strategy'].unique().tolist()}")


print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS (LLM condition only)")
print("=" * 60)
desc = llm_df.groupby(['Model', 'Condition'])['Sent Amount'].agg(
    Mean='mean', SD='std', N='count'
).round(3)
print(desc.to_string())

print("\nOverall by Model:")
print(llm_df.groupby('Model')['Sent Amount'].agg(['mean','std','count']).round(3))

print("\nOverall by Condition:")
print(llm_df.groupby('Condition')['Sent Amount'].agg(['mean','std','count']).round(3))

# RQ1  Identity of opponent
print("\n" + "=" * 60)
print("RQ1 — OPPONENT IDENTITY EFFECT (ANOVA)")
print("=" * 60)

# Aggregate the 10 rounds within each repetition/game so that each repetition is treated as one independent observation 
rq1_data = (
    llm_df
    .groupby(['Model', 'Condition', 'Repetition'])['Sent Amount']
    .mean()
    .reset_index()
)

# Split itno three separate conditions to be compared
ph = rq1_data[rq1_data['Condition'] == 'perceived_human']['Sent Amount']
ai = rq1_data[rq1_data['Condition'] == 'ai_opponent']['Sent Amount']
un = rq1_data[rq1_data['Condition'] == 'unknown']['Sent Amount']

# One-way Anova
f_stat, p_anova = stats.f_oneway(ph, ai, un)

# Effect size test
n_total = len(ph) + len(ai) + len(un)
eta_sq = (f_stat * 2) / (f_stat * 2 + (n_total - 3))

print("\nOne-way ANOVA:")
print(f"F(2, {n_total-3}) = {f_stat:.3f}, p = {p_anova:.4f}, η² = {eta_sq:.3f}")
print(f"Result: {'SIGNIFICANT' if p_anova < 0.05 else 'not significant'}")

# Depending on anova test , turjey hsd explain which pairs of conditons differ from each other
print("\nTukey HSD Post-hoc:")
tukey = pairwise_tukeyhsd(
    rq1_data['Sent Amount'],
    rq1_data['Condition']
)
print(tukey)


# Return amount Descriptive Statictics

# Aggregation approach for Player B return amount
return_rep_means = (
    llm_df
    .groupby(['Model', 'Condition', 'Repetition'])['Returned Amount']
    .mean()
    .reset_index()
)

return_stats = (
    return_rep_means
    .groupby(['Model', 'Condition'])['Returned Amount']
    .agg(['mean', 'std', 'count'])
    .round(3)
)

print("\nReturn Amount by Model and Identity Condition:")
print(return_stats)

#  RQ2 Model Size 
# 8B vs 3B model difference for trust

print("\n" + "=" * 60)
print("RQ2 — MODEL SIZE EFFECT")
print("=" * 60)

# Used to Calculate one mean sent amount per repetition
# This helps avoids treating the 10 rounds within each repetition as independent.
model_rep_means = (
    llm_df
    .groupby(['Model', 'Repetition'])['Sent Amount']
    .mean()
    .reset_index()
)

m8b = model_rep_means[
    model_rep_means['Model'] == 'llama-3.1-8b'
]['Sent Amount']

m3b = model_rep_means[
    model_rep_means['Model'] == 'llama-3.2-3b'
]['Sent Amount']

print(f"\n8B: mean={m8b.mean():.3f}, SD={m8b.std(ddof=1):.3f}, n={len(m8b)}")
print(f"3B: mean={m3b.mean():.3f}, SD={m3b.std(ddof=1):.3f}, n={len(m3b)}")

# Shapiro-Wilk
shapiro_8b = stats.shapiro(m8b)
shapiro_3b = stats.shapiro(m3b)

print("\nShapiro-Wilk Normality Test:")
print(
    f"  8B: W={shapiro_8b.statistic:.4f}, "
    f"p={shapiro_8b.pvalue:.4f} "
    f"({'normality acceptable' if shapiro_8b.pvalue > 0.05 else 'NOT normal'})"
)

print(
    f"  3B: W={shapiro_3b.statistic:.4f}, "
    f"p={shapiro_3b.pvalue:.4f} "
    f"({'normality acceptable' if shapiro_3b.pvalue > 0.05 else 'NOT normal'})"
)

# Welch test for comapring two models 
t_stat, p_val = stats.ttest_ind(
    m8b,
    m3b,
    equal_var=False
)

# cohen's d: standardized effect size between two models
mean_8b = m8b.mean()
mean_3b = m3b.mean()

sd_8b = m8b.std(ddof=1)
sd_3b = m3b.std(ddof=1)

n1 = len(m8b)
n2 = len(m3b)

# Standard Deviation
pooled_sd = np.sqrt(
    ((n1 - 1) * sd_8b**2 + (n2 - 1) * sd_3b**2)
    / (n1 + n2 - 2)
)

cohens_d = (mean_8b - mean_3b) / pooled_sd

print("\nWelch's Independent-Samples t-test:")
print(f"  t = {t_stat:.3f}, p = {p_val:.4f}")

print(f"\nCohen's d = {cohens_d:.3f}")

print(
    f"Result: "
    f"{'SIGNIFICANT' if p_val < 0.05 else 'not significant'}"
)

# RQ3 Trust Evolution 
# Testing whether trust increases or decreases
print("\n" + "=" * 60)
print("RQ3 — TRUST EVOLUTION ACROSS ROUNDS")
print("=" * 60)

for model in ['llama-3.1-8b', 'llama-3.2-3b']:
    print(f"\n{model}:")

    for condition in ['perceived_human', 'ai_opponent', 'unknown']:

        cond_df = llm_df[
            (llm_df['Model'] == model) &
            (llm_df['Condition'] == condition)
        ]

        round_means = cond_df.groupby('Round')['Sent Amount'].mean()

        # Trend measure 
        if len(round_means) > 1:
            change = round_means.iloc[-1] - round_means.iloc[0]
        else:
            change = 0

        print(
            f"  {condition}: "
            f"{round_means.values.round(2)} "
            f"| First-to-last change: {change:.2f}"
        )

# RQ4: Strategy Adaptation to hardcoded strategies
# Whether Player A changes sent amount over rounds against predictible opponent
print("\n" + "=" * 60)
print("RQ4 — ADAPTATION TO HARDCODED STRATEGIES")
print("=" * 60)

for model in ['llama-3.1-8b', 'llama-3.2-3b']:

    print(f"\n{model}:")

    for strategy in ['selfish', 'tit_for_tat']:

        # uses df since theure not "llm" by definition 
        strat_df = df[
            (df['Model'] == model) &
            (df['Strategy'] == strategy)
        ]

        round_means = strat_df.groupby('Round')['Sent Amount'].mean()

        if len(round_means) > 1:
            change = round_means.iloc[-1] - round_means.iloc[0]
        else:
            change = 0

        print(
            f"  {strategy}: "
            f"{round_means.values.round(2)} "
            f"| First-to-last change: {change:.2f}"
        )


# GRAPHS

plt.rcParams.update({'font.size': 13, 'figure.dpi': 150})
colors_model = {'Llama 3.1 8B': '#2196F3', 'Llama 3.2 3B': '#FF9800'}
colors_cond  = {'perceived_human': '#4CAF50', 'ai_opponent': '#F44336', 'unknown': '#9C27B0'}

# Graph RQ1 Mean Amount sent per Identity Condition 
# Bar chart is used to compare models with the identity conditions

fig, ax = plt.subplots(figsize=(8, 5))

cond_order = ['perceived_human', 'ai_opponent', 'unknown']
cond_labels = ['Perceived Human', 'AI Opponent', 'Unknown']

for i, model in enumerate(['llama-3.1-8b', 'llama-3.2-3b']):
    means = [llm_df[(llm_df['Model']==model) & (llm_df['Condition']==c)]['Sent Amount'].mean() for c in cond_order]
    sds   = [llm_df[(llm_df['Model']==model) & (llm_df['Condition']==c)]['Sent Amount'].std() for c in cond_order]

    # Offset bars slighty so they can side by side
    x = np.arange(len(cond_order)) + i * 0.35 - 0.175
    label = 'Llama 3.1 8B' if model == 'llama-3.1-8b' else 'Llama 3.2 3B'
    color = colors_model[label]
    ax.bar(x, means, 0.32, yerr=sds, capsize=4, label=label, color=color, alpha=0.85)

ax.set_xticks(np.arange(len(cond_order)))
ax.set_xticklabels(cond_labels)
ax.set_ylabel('Mean Sent Amount ($)')
ax.set_title('RQ1: Mean Sent Amount by Opponent Identity Condition', fontsize=14)
ax.set_ylim(0, 12)
ax.axhline(5, color='gray', linestyle='--', linewidth=0.8, label='Neutral baseline ($5)')
ax.legend(loc='upper left')
ax.annotate(f'ANOVA: F={f_stat:.2f}, p={p_anova:.4f}', xy=(0.98, 0.97),
            xycoords='axes fraction', fontsize=12, color='gray',
            ha='right', va='top')
plt.tight_layout()
plt.savefig('graph_rq1_identity.png', bbox_inches='tight')
plt.close()
print("\n>>> Saved: graph_rq1_identity.png")

# Graph 2: RQ2 — Model Size Comparison 
# Bar chart for comparing overall sent amount between two models
fig, ax = plt.subplots(figsize=(6, 5))

model_means = [m8b.mean(), m3b.mean()]
model_sds   = [m8b.std(), m3b.std()]
labels      = ['Llama 3.1 8B\n(8B params)', 'Llama 3.2 3B\n(3B params)']
bar_colors  = [colors_model['Llama 3.1 8B'], colors_model['Llama 3.2 3B']]

bars = ax.bar(labels, model_means, yerr=model_sds, capsize=6,
              color=bar_colors, alpha=0.85, width=0.5)
ax.set_ylabel('Mean Sent Amount ($)')
ax.set_title('RQ2: Trust Behaviour by Model Size', fontsize=14)
ax.set_ylim(0, 12)
ax.axhline(5, color='gray', linestyle='--', linewidth=0.8, label='Neutral (5)')

# Labelling each bar
for bar, mean in zip(bars, model_means):
    ax.text(bar.get_x() + bar.get_width()/2, mean + 0.2, f'{mean:.2f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# used to annotate welch's t_test
sig_label = f"Welch's t-test\np={p_val:.4f}, d={cohens_d:.2f}"
ax.annotate(sig_label, xy=(0.65, 0.88), xycoords='axes fraction', fontsize=9, color='gray')
plt.tight_layout()
plt.savefig('graph_rq2_modelsize.png', bbox_inches='tight')
plt.close()
print(">>> Saved: graph_rq2_modelsize.png")

#  Graph 3: RQ3 — Trust Evolution Over Rounds 
# Line plot side by side for each model showing mean amount

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
titles = ['Llama 3.1 8B', 'Llama 3.2 3B']
models = ['llama-3.1-8b', 'llama-3.2-3b']

for ax, model, title in zip(axes, models, titles):
    for condition in cond_order:
        cond_df = llm_df[(llm_df['Model']==model) & (llm_df['Condition']==condition)]
        round_means = cond_df.groupby('Round')['Sent Amount'].mean()
        round_sds   = cond_df.groupby('Round')['Sent Amount'].std()
        rounds = round_means.index.tolist()
        label = condition.replace('_', ' ').title()
        color = colors_cond[condition]
        ax.plot(rounds, round_means.values, marker='o', label=label, color=color, linewidth=2)

        # shaded band area
        ax.fill_between(rounds,
                        round_means.values - round_sds.values,
                        round_means.values + round_sds.values,
                        alpha=0.12, color=color)
    ax.set_title(title)
    ax.set_xlabel('Round')
    ax.set_ylabel('Mean Sent Amount ($)')
    ax.set_ylim(0, 12)
    ax.set_xticks(range(1, 11))
    ax.axhline(5, color='gray', linestyle='--', linewidth=0.8)
    ax.legend(fontsize=9)

fig.suptitle('RQ3: Trust Evolution Across Rounds by Identity Condition', fontsize=16)
plt.tight_layout()
plt.savefig('graph_rq3_evolution.png', bbox_inches='tight')
plt.close()
print(">>> Saved: graph_rq3_evolution.png")

# Graph 4 RQ4 Strategy Adaptation 
# simmilar to grapch three but behaviour is now compared against two harcoded opponents using opponent strategies
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
strat_colors = {'selfish': '#E91E63', 'tit_for_tat': '#2196F3'}
strat_labels = {'selfish': 'Selfish (returns $0)', 'tit_for_tat': 'Tit-for-Tat'}

for ax, model, title in zip(axes, models, titles):
    for strategy in ['selfish', 'tit_for_tat']:
        strat_df = df[(df['Model']==model) & (df['Strategy']==strategy)]
        round_means = strat_df.groupby('Round')['Sent Amount'].mean()
        round_sds   = strat_df.groupby('Round')['Sent Amount'].std()
        rounds = round_means.index.tolist()
        ax.plot(rounds, round_means.values, marker='o',
                label=strat_labels[strategy],
                color=strat_colors[strategy], linewidth=2)
        ax.fill_between(rounds,
                        round_means.values - round_sds.values,
                        round_means.values + round_sds.values,
                        alpha=0.12, color=strat_colors[strategy])
    ax.set_title(title)
    ax.set_xlabel('Round')
    ax.set_ylabel('Mean Sent Amount ($)')
    ax.set_ylim(0, 12)
    ax.set_xticks(range(1, 11))
    ax.axhline(5, color='gray', linestyle='--', linewidth=0.8)
    ax.legend(fontsize=9)

fig.suptitle('RQ4: Trust Adaptation Against Hardcoded Opponent Strategies', fontsize=16)
plt.tight_layout()
plt.savefig('graph_rq4_strategies.png', bbox_inches='tight')
plt.close()
print(">>> Saved: graph_rq4_strategies.png")

print("\n>>> Analysis complete. Four graphs saved.")
