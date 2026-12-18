# Analysis workflow

Run stages in this order after obtaining the public inputs and creating the
expected local `res/` directories:

1. **Preprocessing and aridity** — harmonize SPEI and NDVI products, build the
   non-desert mask, and create the 0.5° monthly products.
2. **MYD detection** — detect monthly multi-year drought components from
   SPEI-12, compare candidate definitions with the annual reference, and retain
   the selected `dur13_gap2` catalogue.
3. **Ecosystem stability** — derive kNDVI anomalies, screen event–pixel
   responses, and calculate Loss, T1, T2, Rt and Rs. Aggregate relative HH/HL/LH/LL
   states under the selected A/B/C schemes.
4. **Threshold analysis** — construct dose metrics and compare linear and
   piecewise weighted logit/WLS models for `Dose_Total -> LL_Ratio_w`.
5. **Robustness checks** — run the C1 and C4–C7 checks after the main result is
   reproduced; record seeds and bootstrap counts.
6. **Figures** — render main/supplementary figures and their source-data tables
   from existing analysis tables.

The principal result in the current working project is a breakpoint near
`Dose_Total = 7.88` under scheme B. This value is a provenance note, not a
hard-coded scientific constant; it should be regenerated and checked against
the released input tables.

