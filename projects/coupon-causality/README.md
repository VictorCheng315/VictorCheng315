# Retail coupons and incremental spending

**Group work · University of Chicago**

This was a collaborative course project. Results and code reflect the team's work and are not solely mine.

Our team examined 30 campaigns across 2,500 households. Recipients spent 4.5 times as much as nonrecipients. After adjustment, estimated lift was +1.8% (95% CI: -5.2% to +9.1%). We could not establish a positive effect. The function below uses a regularized optimization to match household characteristics. It requires NumPy as np and scipy.optimize.minimize.

### Original source excerpt

From `coupon_causal_analysis.ipynb`. This excerpt is for review, not a standalone program. The summary was prepared with AI assistance.

```python
def entropy_balance(Xc, target, q, ridge=0.02):
    """Entropy balancing: find control weights whose weighted mean is as close as possible to `target`.

    The weights have the form w_i ∝ q_i · exp(x_i'λ); λ minimizes a convex function.
    q are the starting weights (in the bootstrap, how many times each household was drawn).
    ridge > 0 allows a tiny remaining imbalance in exchange for more stable weights: when the
    treated mean sits at the edge of the range of the controls, exact balance would put
    almost all the weight on one or two households.
    """
    Z = Xc - target

    def dual(lam):
        s = Z @ lam
        m = s.max()
        ew = q * np.exp(s - m)
        tot = ew.sum()
        return m + np.log(tot) + 0.5 * ridge * lam @ lam, (ew @ Z) / tot + ridge * lam

    r = minimize(dual, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=300))
    s = Z @ r.x
    wts = q * np.exp(s - s.max())
    return wts / wts.sum()
```
