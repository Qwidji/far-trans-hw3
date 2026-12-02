# Hand check: one user's Latest-buy nDCG@10 (independent of starter code)

User `870E…5600 (customer ID truncated)`, method `latest_buy`, cutoff 2021-06-01, window to 2021-07-01 (exclusive).
Source: raw `transactions.csv`, filtered with `awk` (not the starter).

Future Buy rows in the window: GRS014003032 (06-09, 06-16), GRS191213008 (06-11)
→ truth set = {GRS014003032, GRS191213008} (binary, 2 distinct assets; the repeat buy counts once).

Last pre-cutoff Buy per ISIN (transactionID ≥ 0), newest first:
2021-05-31 GRS014003032 · 2021-05-20 GRS426003000 · 2021-05-11 GRS015003007 · 2021-03-18 GRS191213008 · 2021-02-15 GRS323003012
This equals ranks 1–5 of `latest_buy` in `predictions.csv`; ranks 6–10 are popularity fill.

Relevant at ranks 1 and 4:
DCG  = 1/log2(2) + 1/log2(5) = 1 + 0.4307 = 1.4307
IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
nDCG@10 = 1.4307 / 1.6309 = **0.8772**  — starter `per_user.csv`: 0.8772153153 ✔
