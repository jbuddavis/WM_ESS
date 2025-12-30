import numpy as np

def alignment_cost(zA, zB):
    # simple cost: absolute thickness mismatch
    return abs(zA - zB)

def softmax(x, temp=1.0):
    x = np.array(x, dtype=float)
    x = -x / max(temp, 1e-6)
    x -= x.max()
    ex = np.exp(x)
    return ex / ex.sum()

def pairwise_prob_alignment(boundsA, boundsB, temp=1.5):
    # order-preserving alignment probabilities via DP softmax
    n, m = len(boundsA), len(boundsB)
    if n==0 or m==0:
        return np.zeros((n,m))
    C = np.zeros((n,m))
    for i in range(n):
        for j in range(m):
            C[i,j] = alignment_cost(boundsA[i], boundsB[j])
    # convert each row to probabilities (greedy-softmax)
    P = np.vstack([softmax(C[i,:], temp) for i in range(n)])
    return P

def sample_global_alignment(bounds_list, temp=1.5, n_samples=50):
    # very light sampler: correlate neighbors left->right, top->bottom
    # bounds_list: list of arrays of boundary depths per well in section order
    samples = []
    for _ in range(n_samples):
        alignments = []
        for k in range(len(bounds_list)-1):
            A, B = bounds_list[k], bounds_list[k+1]
            P = pairwise_prob_alignment(A, B, temp=temp)
            # sample j for each i
            js = []
            for i in range(len(A)):
                if P.shape[1]==0:
                    js.append(None)
                else:
                    j = int(np.random.choice(np.arange(P.shape[1]), p=P[i]))
                    js.append(j)
            alignments.append(js)
        samples.append(alignments)
    return samples
