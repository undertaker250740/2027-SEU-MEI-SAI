# Independent audit of the canonical-delegation run

The replay uses the packaged model and the five supplied COMAP CSV files.
It checks the rolling replay against `output/adaptive_model/backtest.csv`.

```powershell
python -B 编程交付/validation/rolling/audit_rolling.py
python -B 编程交付/validation/test_forecast_cutoff.py
python -B 编程交付/validation/challenger/compare_first_calibration.py
python -B 编程交付/validation/robustness/validate_robustness.py
python -B 编程交付/validation/m_independent/audit_decision_metrics.py
```

Run the commands from the extracted project root. The model normalizes the
Lebanon delegation code before fitting and links its historical medal record.

## Checks on the corrected forecasts

- The rolling replay reproduced the six sets of published point errors, interval
  coverage and widths, and first-medal expectations and Brier scores. It contains
  1,251 delegation–edition evaluation rows and 461 first-medal candidate rows.
  Masking current and later outcomes yielded zero differences in the six
  historical forecasts, conditional on the data universe and host information.
- The strong-team interval trial uses the 78 records with at least 20 medals at
  the previous Games. The 2004 results initialize the calibration and 65 records
  from five later Games are evaluated. At origin \(t\), the adjustment is the
  sorted residual at rank \(\lceil 0.9(n+1)\rceil\) among the \(n\) earlier records.
  The residual is the distance of the true count outside the original interval,
  with zero for an inside count. Apply the adjustment to both ends, clipping at
  zero on the lower side. Gold coverage rises from 83.1% to 90.8% and mean interval
  score falls from 28.48 to 26.43. Total coverage rises from 81.5% to 86.2%, while
  its score rises from 69.97 to 73.28. The score equals width plus twenty times
  the miss distance. Repeated delegations share medal pools, so the audit
  provides empirical evidence without a formal future coverage guarantee.
- Historical eligibility differs from observed participation on 34 of 1,251
  evaluation rows. These records contribute 228.73 of 1,841.46 total absolute
  medal errors. One of 26 historical first-medal winners, Kosovo in 2016, was
  outside the forecast candidate set. The eligibility decomposition uses
  participation observed after the Games and is diagnostic.
- The first-medal frequency benchmark assigns every eligible candidate the
  same past observed win rate, with one-half event and one observation of
  Jeffreys smoothing. Over the five evaluable Games, the fixed-pool forecast
  has a mean Brier score of 0.05352 versus 0.05436 for the frequency benchmark.
  It wins in four Games and loses in Paris. Its mean within-Games AUROC is 0.674.
  The roster-size challenger raises the six-Games mean Brier score from 0.05037
  to 0.05079 and raises first-medal count MAE from 1.599 to 1.606.
- Reconciliation, programme conservation, coaching transfer, and concentration
  checks pass. The eight Monte Carlo seeds give a 1–6 interval for the number of
  first-time medalists. Three is the mode in six seeds and two in the others.
  The probability of exactly three ranges from 22.02% to 23.80%. These replications
  hold the model and programme fixed.
