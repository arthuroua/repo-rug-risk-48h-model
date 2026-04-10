# arthur-repo-rug-risk-48h

Short-horizon risk model for GitHub/Web3 repositories.

## Outputs
- `risk_score` in range [0, 1]
- `risk_class_id`:
  - `0` low
  - `1` medium
  - `2` high
  - `3` critical

## Input features
1. days_since_last_commit
2. commit_velocity_7d
3. new_contributors_30d
4. issue_burst_ratio
5. stars_growth_7d
6. license_missing
7. readme_risk_flags
8. suspicious_install_patterns
9. dependency_churn_14d
10. security_policy_exists

## Notes
This model is designed as an early-warning signal and should be combined with manual review.
