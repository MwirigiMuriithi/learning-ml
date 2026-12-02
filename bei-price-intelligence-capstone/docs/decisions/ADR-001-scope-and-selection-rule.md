# ADR-001: Scope and champion selection rule

Status: proposed (fill the date and sign off BEFORE looking at backtest results)

## Scope
- Frequency: monthly (WFP) first; weekly maize (Zindi / KAMIS export) as a case study.
- Commodities: maize_white, beans, potatoes_irish (Tier 1); tomatoes, kale, onions (Tier 2).
- Horizons: 1, 2, 3, 6 months (monthly); 1, 2, 4, 8 weeks (weekly).

## Validation
Rolling-origin expanding window; last N periods locked (`locked_test_periods`) and evaluated once.

## Champion rule (as implemented in `bei.training.train.select_champion`)
An ML candidate becomes champion only if its pooled rMAE at the main horizon is at least `selection.min_improvement`
(3%) better than the best baseline (naive or seasonal naive). Otherwise the best baseline ships.

## Not yet in the rule (add in Stage 8)
Diebold-Mariano significance, no commodity group worse than naive by more than 5%, 80% interval coverage in 75-85%.
