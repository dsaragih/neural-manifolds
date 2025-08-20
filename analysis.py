import argparse
from glob import glob
import os
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from scipy.stats import ks_2samp
from scipy.stats import sem

parser = argparse.ArgumentParser()
parser.add_argument('--work_dir', type=str, default='/root/workspace/flow-to-learn/detectron-results')
parser.add_argument('--dataset', type=str, default='cifar10')
parser.add_argument('--significance', '--alpha', type=float, default=0.05)
parser.add_argument('--max_epochs', '-n', type=int, default=100)
parser.add_argument('--use_last_n_vals', type=int, default=3)
args = parser.parse_args()

def load_detectron_results(run_name, dataset, mode='P'):
    # mode: 'P' or 'Q'
    pattern = os.path.join(run_name, f'detectron_nat10_{dataset}_N*_seed*', f'val_dict_{mode}_epoch_*.pth')
    files = glob(pattern)
    records = []
    for f in files:
        d = torch.load(f)
        d['logits'] = d['logits'].numpy()  # Convert logits to numpy
        records.append(d)

    return pd.DataFrame(records)


tp = load_detectron_results(args.work_dir, args.dataset, mode='P')
tq = load_detectron_results(args.work_dir, args.dataset, mode='Q')

tp['rejection_rate'] = (1 - tp['count'] / tp['N'])
tq['rejection_rate'] = (1 - tq['count'] / tq['N'])


def n_or_last(df, n):
    # Return the row where epoch == n, or the row with the largest epoch less than n,
    # or the row with the largest epoch if none are less than or equal to n.
    if len(df) == 0:
        return None
    df_sorted = df.sort_values('epoch')
    exact = df_sorted[df_sorted['epoch'] == n]
    if not exact.empty:
        return exact.iloc[0]
    less = df_sorted[df_sorted['epoch'] < n]
    if not less.empty:
        return less.iloc[-1]
    # If all epochs are greater than n, return the smallest epoch
    return df_sorted.iloc[0]

def query_seed_sample_column(df, column, N):
    # max_idx is the number of epochs in df
    df_sorted = df.sort_values('epoch')
    # Get the last n unique epochs
    unique_epochs = df_sorted['epoch'].unique()
    assert len(unique_epochs) >= args.use_last_n_vals, f"DataFrame has only {len(unique_epochs)} unique epochs, but use_last_n_vals is set to {args.use_last_n_vals}"
    last_n_epochs = unique_epochs[-args.use_last_n_vals:]
    overall = []
    for epoch in last_n_epochs:
        seed_row = [n_or_last(df.query(f'seed=={seed} and N=={N}'), epoch)[column] for seed in df.query(f'N=={N}').seed.unique()]
        overall.append(np.array(seed_row))
    # Concat
    return np.concatenate(overall, axis=0)

query_seed_sample_column(tp, 'val_accuracy', 20)
breakpoint()#
alpha = args.significance  # significance  level
max_epochs = args.max_epochs  # max epochs to consider for ensemble size
Ns = sorted(tp['N'].unique())
print('→ Showing in-distribution test results')
print('N =', ', '.join(map(str, Ns)))
for N in Ns:
    null = query_seed_sample_column(tp, 'val_accuracy', N)
    alt = query_seed_sample_column(tq, 'val_accuracy', N)

    null_copy = query_seed_sample_column(tp, 'val_copy_accuracy', N)
    alt_copy = query_seed_sample_column(tq, 'val_copy_accuracy', N)
    print('Mean detector accuracy (P):', f'{np.mean(null):.4f} \u00B1 {sem(null):.4f}'.replace('0.', '.'),
          f'| (Q) : {np.mean(alt):.4f} \u00B1 {sem(alt):.4f}'.replace('0.', '.'),
          f'| N={N}, alpha={alpha:.4f}',
          sep=' ')
    print('Mean detector copy accuracy (P):', f'{np.mean(null_copy):.4f} \u00B1 {sem(null_copy):.4f}'.replace('0.', '.'),
          f'| (Q) : {np.mean(alt_copy):.4f} \u00B1 {sem(alt_copy):.4f}'.replace('0.', '.'),
          f'| N={N}, alpha={alpha:.4f}',
          sep=' ')
    
print('→ Running Disagreement Test')
print('N =', ', '.join(map(str, Ns)))    
for N in Ns:
    # Count here is the number of samples agreed upon by detectron and base.
    null = query_seed_sample_column(tp, 'count', N)
    alt = query_seed_sample_column(tq, 'count', N)
    alt = np.array(alt)
    null = np.array(null)
    X = np.arange(0, N + 2, 1)[:, None]
    tpr = (np.array(alt) < X)
    fpr = (np.array(null) < X).mean(1)

    thresh = np.where(fpr <= alpha)[0][-1] # last index where null >= X

    tpr_sem_at_5 = sem(tpr[thresh])
    tpr = tpr.mean(1)
    tpr_mean_at_5 = tpr[thresh]
    auc = np.trapz(tpr, fpr)
    print(f'TPR: {tpr_mean_at_5:.2f} \u00B1 {tpr_sem_at_5:.2f}'.replace('0.', '.'), f'AUC: {auc:.3f}', sep=' ',
          end=' | ' if N != Ns[-1] else '')
    
    null_dar = query_seed_sample_column(tp, 'rejection_rate', N)
    alt_dar = query_seed_sample_column(tq, 'rejection_rate', N)
    alt_dar = np.array(alt_dar)
    null_dar = np.array(null_dar)

    print(f'| Rejection Rate: {np.mean(null_dar):.2f} \u00B1 {sem(null_dar):.2f}'.replace('0.', '.'),
          f'| (Q) {np.mean(alt_dar):.2f} \u00B1 {sem(alt_dar):.2f}'.replace('0.', '.'),
          f'| N={N}, alpha={alpha:.4f}',
          sep=' ')

print('\n→ Running Entropy Test')
print('N =', ', '.join(map(str, Ns)))
for N in Ns:
    p_entropy = []
    p_probs = query_seed_sample_column(tp, 'logits', N) # N_seeds x [logits_shape]
    # p_probs_copy = p_probs.copy()  # Copy logits to avoid modifying the original
    p_probs_copy = query_seed_sample_column(tp, 'copy_logits', N) # N_seeds x [logits_shape]
    for i, probs in enumerate(p_probs):
        # probs = tp.query(f'seed=={seed} and N=={N}').iloc[:max_epochs - 1].logits.map(lambda x: softmax(x, axis=-1)).mean()
        # probs = n_or_last(tp.query(f'seed=={seed} and N=={N}'), max_epochs - 1).logits
        probs = (softmax(probs, axis=-1) + softmax(p_probs_copy[i], axis=-1)) / 2
        entropy = (-np.log(probs) * probs).sum(1)
        p_entropy.append(entropy)
    p_entropy = np.stack(p_entropy)

    q_entropy = []
    q_probs = query_seed_sample_column(tq, 'logits', N) # N_seeds x [logits_shape]
    # q_probs_copy = q_probs.copy()  # Copy logits to avoid modifying the original
    q_probs_copy = query_seed_sample_column(tq, 'copy_logits', N) # N_seeds x [logits_shape]
    for i, probs in enumerate(q_probs):
        # probs = tq.query(f'seed=={seed} and N=={N}').iloc[:max_epochs - 1].logits.map(lambda x: softmax(x, axis=-1)).mean()
        # probs = n_or_last(tq.query(f'seed=={seed} and N=={N}'), max_epochs - 1).logits
        probs = (softmax(probs, axis=-1) + softmax(q_probs_copy[i], axis=-1)) / 2
        entropy = (-np.log(probs) * probs).sum(1)
        q_entropy.append(entropy)

    q_entropy = np.stack(q_entropy)

    # Null: Compare each p_entropy to the rest of p_entropy (should be similar)
    null_tests = []
    for i, s1 in enumerate(p_entropy):
        s2 = p_entropy[np.arange(len(p_entropy)) != i].flatten()
        # Alternative hypothesis: s1 < s2 (i.e., s1 has lower entropy than the rest)
        null_tests.append(ks_2samp(s1, s2, alternative='less').pvalue)

    null = np.array(null_tests)

    # Alt: Compare each q_entropy to all p_entropy (should be greater if q > p)
    alt_tests = []
    s2 = p_entropy.flatten()
    for s1 in q_entropy:
        alt_tests.append(ks_2samp(s1, s2, alternative='less').pvalue)

    breakpoint()
    alt = np.array(alt_tests)

    if max(alt) < min(null):
        tpr_mean_at_5 = 1
        tpr_sem_at_5 = 0
        auc = 1
    else:
        X = np.arange(0, 1, 0.00001)[:, None]
        tpr = (np.array(alt) < X)
        fpr = (np.array(null) < X).mean(1)

        thresh = np.where(fpr <= alpha)[0][-1]

        tpr_sem_at_5 = sem(tpr[thresh])
        tpr = tpr.mean(1)
        tpr_mean_at_5 = tpr[thresh]
        auc = np.trapz(tpr, fpr)

    print(f'TPR: {tpr_mean_at_5:.2f} \u00B1 {tpr_sem_at_5:.2f}'.replace('0.', '.'), f'AUC: {auc:.3f}', sep=' ',
          end=' | ' if N != Ns[-1] else '')
print()
