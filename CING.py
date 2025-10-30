import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns


def get_non_dominated_group(candidates: pd.DataFrame, confidence_level: float = 95):
    if candidates is None:
        raise ValueError("Candidates must be provided")
    if candidates.empty:
        raise ValueError("Candidates must not be empty")
    if not isinstance(candidates, pd.DataFrame):
        raise ValueError("Candidates must be a DataFrame")
    if 'coverage' not in candidates.columns:
        raise ValueError("Candidates must have a 'coverage' column")
    if 'nmpiw' not in candidates.columns:
        raise ValueError("Candidates must have a 'nmpiw' column")
    if 'label' not in candidates.columns:
        raise ValueError("Candidates must have a 'label' column")
    df = candidates.copy()

    # Calculating Coverage Errors
    df['coverage'] = abs(df['coverage'].astype(float) - confidence_level)

    # Min-max normalization within each column
    df_numeric = df.select_dtypes(include=['number'])  # Select only numeric columns
    df[df_numeric.columns] = (df_numeric - df_numeric.min()) / (df_numeric.max() - df_numeric.min())

    # Get the non-dominated group
    non_dominated_group = []
    dominated_group = []
    for i in range(df.shape[0]):
        candidate = df.iloc[i]
        dominated = False
        for j in range(df.shape[0]):
            if i == j:
                continue
            other_candidate = df.iloc[j]
            if (candidate['coverage'] >= other_candidate['coverage'] and candidate['nmpiw'] >= other_candidate[
                'nmpiw']):
                dominated = True
                break
        if not dominated:
            non_dominated_group.append(candidate)
        else:
            dominated_group.append(candidate)

    return pd.DataFrame(non_dominated_group), pd.DataFrame(dominated_group)


def cing_score(candidates: pd.DataFrame, coverage_weight: float = 0.5, confidence_level: float = 95):
    df = candidates.copy()
    non_dominated_group, dominated_group = get_non_dominated_group(df, confidence_level)
    non_dominated_group['score'] = coverage_weight * non_dominated_group['coverage'] + (1 - coverage_weight) * \
                                   non_dominated_group['nmpiw']
    return non_dominated_group.sort_values(by='score', ascending=True, ignore_index=True).reset_index(
        inplace=False).drop(columns='index')


def cing_plot(candidates: pd.DataFrame, coverage_weight: float = 0.5, path: str = None, confidence_level: float = 95,
              width=10, height=6, marker_size=100, font_size=12, title_size=14, xlabel = None, ylabel = None, title = None):
    df = candidates.copy()
    non_dominated_group, dominated_group = get_non_dominated_group(df, confidence_level)
    # assign colors to individuals in the non-dominated group
    num_candi = non_dominated_group.shape[0]
    ranked = cing_score(candidates=candidates, coverage_weight=coverage_weight, confidence_level=confidence_level)
    # first_cov = ranked.iloc[0]['coverage']
    # first_nmpiw = ranked.iloc[0]['nmpiw']
    first = ranked.iloc[:1]
    colors = sns.color_palette("tab10", num_candi + 1)  # +1 for dominated

    plt.figure(figsize=(width, height))
    sns.set_style('white')
    sns.set_context('paper')

    for n in range(len(non_dominated_group) - 1, -1, -1):
        sns.scatterplot(x='coverage', y='nmpiw', data=ranked.iloc[n:n + 1], color=colors[n], s=marker_size,
                        label=ranked.iloc[n]['label'])

    sns.scatterplot(x='coverage', y='nmpiw', data=dominated_group, color=colors[-1], alpha=0.3, s=marker_size,
                    label='Dominated Group')

    sns.scatterplot(x='coverage', y='nmpiw', data=first, color='red', marker='s', facecolors='none', edgecolors='red',
                    s=marker_size, label=f'Best: {ranked.iloc[0]['label']}')
    plt.xlabel('Coverage Error' if xlabel is None else xlabel, fontsize=font_size)
    plt.ylabel('Normalized Mean Prediction Interval Width' if ylabel is None else ylabel, fontsize=font_size)
    plt.xticks(fontsize=font_size)
    plt.title(
        f'CING Plot with Weight for Coverage equals to {coverage_weight} and Confidence Level at {confidence_level}%' if title is None else title, fontsize=title_size)

    if path is not None:
        plt.savefig(path)
    plt.show()
