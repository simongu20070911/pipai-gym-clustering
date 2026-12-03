"""Gym member segments: who should get the monthly $10 extras credit?

PiPAI individual model assignment (clustering). Simon Gu.
Run:  python analyze.py
Prints every number used in the slides and writes the files in results/.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA = "data/gym_members.csv"
FEATURES = ["age", "visits_per_month", "avg_visit_minutes", "classes_per_month",
            "months_member", "monthly_extras_spend"]      # member_id left out: a label, not a trait
K = 4                                                     # chosen from the elbow below
KS = range(1, 9)

# finance's assumptions, applied member by member
CREDIT_COST = 10          # every member who gets the credit uses it
SPEND_CUTOFF = 20         # members spending >= $20/month would spend the same anyway
EXTRA_SPEND = 25          # members under $20 spend $25 more with the credit
MARGIN = 0.60             # margin on extras
NET_UNDER = EXTRA_SPEND * MARGIN - CREDIT_COST   # +$5
NET_OVER = -CREDIT_COST                          # -$10
BREAK_EVEN_SHARE = -NET_OVER / (NET_UNDER - NET_OVER)   # share of under-$20 members needed to break even = 2/3

NEW_MEMBER = dict(age=30, visits_per_month=4, avg_visit_minutes=42, classes_per_month=1,
                  months_member=5, monthly_extras_spend=10)


def member_net(spend):
    return np.where(np.asarray(spend) < SPEND_CUTOFF, NET_UNDER, NET_OVER)


def fit(Ztr, k):
    return KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Ztr)


def spread(Z, centers):
    """Sum of squared distances from each member to the nearest given center (no refit)."""
    return float(((Z[:, None, :] - centers[None, :, :]) ** 2).sum(-1).min(1).sum())


def main():
    df = pd.read_csv(DATA)
    print(f"Data: {len(df)} members, averages over the last 3 months; "
          f"average extras spend ${df.monthly_extras_spend.mean():.2f}/month")
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED)
    print(f"Split (seed {SEED}): {len(tr)} train / {len(te)} test")
    print(f"Features: {FEATURES}; left out: member_id")
    scaler = StandardScaler().fit(tr[FEATURES])           # scaling fitted on training members only
    Ztr, Zte = scaler.transform(tr[FEATURES]), scaler.transform(te[FEATURES])

    print("\n=== Elbow: within-group spread (sum of squared distances, scaled units) ===")
    rows, models = [], {}
    for k in KS:
        m = fit(Ztr, k)
        models[k] = m
        rows.append((k, m.inertia_, spread(Zte, m.cluster_centers_)))
    el = pd.DataFrame(rows, columns=["k", "train spread", "test spread (train centers)"])
    el["train drop vs k-1"] = -el["train spread"].diff()
    el["test drop vs k-1"] = -el["test spread (train centers)"].diff()
    print(el.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    t1, tk = el.loc[el.k == 1, "test spread (train centers)"].item(), el.loc[el.k == K, "test spread (train centers)"].item()
    print(f"test members: spread {t1:,.1f} at k = 1 (baseline) vs {tk:,.1f} at k = {K}: "
          f"{1 - tk / t1:.0%} lower")

    km = models[K]
    cent = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)

    # assign every member (train + test) with the fitted model
    df["segment"] = km.predict(scaler.transform(df[FEATURES]))
    df["net_if_credited"] = member_net(df.monthly_extras_spend)
    tr_seg = km.labels_

    # name segments from the centroids (order fixed by the centroid traits, not by k-means' label numbers)
    names = {}
    for s, c in cent.iterrows():
        if c.visits_per_month < 6:
            names[s] = "Drifters"
        elif c.age >= 55:
            names[s] = "Steady seniors"
        elif c.visits_per_month >= 14:
            names[s] = "Gym regulars"
        else:
            names[s] = "Class spenders"
    assert len(set(names.values())) == K, names
    df["segment_name"] = df.segment.map(names)

    print(f"\n=== k = {K} segment centers (average member, original units; fitted on training members) ===")
    show = cent.round(1)
    show.insert(0, "segment", [names[s] for s in show.index])
    show["train members"] = np.bincount(tr_seg, minlength=K)
    print(show.to_string(index=False))

    # decision: credit a segment if its training members are, on balance, worth crediting
    under = pd.Series(tr.monthly_extras_spend.values < SPEND_CUTOFF).groupby(tr_seg).mean()
    credit = {s: under[s] > BREAK_EVEN_SHARE for s in range(K)}
    print(f"\n=== Decision: credit a segment if more than {BREAK_EVEN_SHARE:.0%} of its training members "
          f"spend under ${SPEND_CUTOFF} (break-even: +${NET_UNDER:g} each vs ${NET_OVER:g} each) ===")
    for s in range(K):
        print(f"{names[s]:15s} share under ${SPEND_CUTOFF}: {under[s]:.0%} -> {'CREDIT' if credit[s] else 'no credit'}")

    def decide(member):
        """Return (segment name, gets the credit?) for one member's features."""
        s = int(km.predict(scaler.transform(pd.DataFrame([member])[FEATURES]))[0])
        return names[s], bool(credit[s])

    seg, gets = decide(NEW_MEMBER)
    print(f"new member {NEW_MEMBER} -> {seg}, {'gets' if gets else 'does not get'} the credit")

    print("\n=== Segment table, all 330 members (train + test) ===")
    tab = df.groupby("segment_name").agg(
        members=("member_id", "size"),
        age=("age", "mean"),
        visits=("visits_per_month", "mean"),
        minutes=("avg_visit_minutes", "mean"),
        classes=("classes_per_month", "mean"),
        months=("months_member", "mean"),
        extras_avg=("monthly_extras_spend", "mean"),
        extras_median=("monthly_extras_spend", "median"),
        share_under_20=("monthly_extras_spend", lambda v: (v < SPEND_CUTOFF).mean()),
        net_if_credited=("net_if_credited", "sum"),
    )
    tab["credit"] = [credit[[k for k, v in names.items() if v == n][0]] for n in tab.index]
    print(tab.to_string(float_format=lambda v: f"{v:.1f}"))

    print("\n=== Monthly net from the credit, member by member, all 330 members ===")
    base = int(df.net_if_credited.sum())
    v1 = int(df.loc[df.segment.map(credit), "net_if_credited"].sum())
    n_base, n_v1 = len(df), int(df.segment.map(credit).sum())
    print(f"baseline (credit to all {n_base}): ${base:,}/month "
          f"({(df.monthly_extras_spend < SPEND_CUTOFF).sum()} under $20 at +$5, "
          f"{(df.monthly_extras_spend >= SPEND_CUTOFF).sum()} at or over $20 at -$10)")
    cred = df[df.segment.map(credit)]
    print(f"v1 (credit only to {', '.join(sorted({names[s] for s in credit if credit[s]}))}, {n_v1} members): "
          f"${v1:,}/month ({(cred.monthly_extras_spend < SPEND_CUTOFF).sum()} under $20, "
          f"{(cred.monthly_extras_spend >= SPEND_CUTOFF).sum()} at or over)")
    print(f"difference: ${v1 - base:,}/month, ${12 * (v1 - base):,}/year; credits sent {n_v1} instead of {n_base}")
    best = int(df.loc[df.monthly_extras_spend < SPEND_CUTOFF, "net_if_credited"].sum())
    print(f"(for reference: crediting exactly the under-$20 members would make ${best:,}/month)")

    # files
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(el.k, el["train spread"] / len(tr), "o-", label=f"training members ({len(tr)})")
    ax.plot(el.k, el["test spread (train centers)"] / len(te), "s--", label=f"test members ({len(te)}), no refit")
    ax.axvline(K, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("number of groups k")
    ax.set_ylabel("spread per member\n(avg squared distance to group center)")
    ax.set_xticks(list(KS))
    ax.set_title("Elbow at k = 4 on both training and test members")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("results/elbow.png", dpi=200)
    el.to_csv("results/elbow.csv", index=False)
    show.to_csv("results/centers.csv", index=False)
    df[["member_id", "segment_name"]].to_csv("results/assignments.csv", index=False)
    tab.to_csv("results/segments.csv")
    print("\nWrote results/elbow.png, elbow.csv, centers.csv, assignments.csv, segments.csv")


if __name__ == "__main__":
    main()
