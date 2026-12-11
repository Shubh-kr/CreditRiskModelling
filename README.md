# Credit Risk Modelling: Probability of Default to Capital Reserve

A case study that estimates each credit-card borrower's probability of default, groups borrowers into risk grades, and turns those grades into the capital a lender should hold against its portfolio.

![Credit risk modelling](image/banner.png)

## Problem

A lender has to keep capital aside to absorb losses when borrowers default. A flat rule (for example 8% of risk-weighted assets) ignores how risky each borrower actually is. This case study asks how much capital the portfolio needs if the reserve is set from modelled default risk instead.

## Data

30,000 credit-card clients in Taiwan, April to September 2005 (the UCI "Default of Credit Card Clients" dataset): credit limit, education, marital status, age, six months of repayment status, bill amounts and payments, and whether the client defaulted the next month. The notebook reads it from a public CSV at run time.

## Approach

All steps are in [`Case Study - Credit Risk Modelling - FINAL version.ipynb`](Case%20Study%20-%20Credit%20Risk%20Modelling%20-%20FINAL%20version.ipynb).

1. **Feature engineering:** collapse education and marital status to binary flags, treat early or on-time payments as 0 months late, add 3- and 6-month average bills and payments and credit utilisation. The `SEX` column is dropped so the model does not price risk by gender.
2. **Point-in-time PD (PIT-PD):** logistic regression on an 80/20 train/test split, scored with 10-fold cross-validated ROC AUC.
3. **Consumer risk grades (CRG):** k-means with 6 clusters on the latest bill amount and PIT-PD. Each grade's PD (CRG-PD) is the mean PIT-PD of its training borrowers.
4. **Back-test:** compare each grade's CRG-PD with the actual default rate of test-set borrowers assigned to it.
5. **Obligatory capital:** for each grade, outstanding balance × CRG-PD, summed over the portfolio.

## Results

From the notebook's saved outputs:

| Step | Result | Cells |
|---|---|---|
| PIT-PD model | 10-fold CV ROC AUC **0.651** (standard deviation 0.014) | 60–61 |
| Risk grades | 6 grades holding 1% to 54% of borrowers, with CRG-PD from 0.116 to 0.264 | 86, 90 |
| Back-test | CRG-PD is within 11% of the test default rate for 3 of the 6 grades; the smallest grade (221 training borrowers) is off by 57% | 101–103 |
| Capital reserve | **NT$322.4M** against NT$1,536.7M outstanding, i.e. **21.0%** of the balance | 112–114 |

![Risk grades by PIT-PD and bill amount](image/crg_clusters.png)

*The six risk grades plotted by PIT-PD (x) and latest bill amount (y), from the notebook.*

## Limitations

- An ROC AUC of 0.65 means the PD model separates defaulters only modestly. A tree-based model or more of the repayment history would likely do better.
- The k-means features are not scaled, so the bill amount (up to about NT$1M) outweighs PD (0 to 0.5). The plot shows the grades are close to bill-amount bands, which is why the grade PDs sit close together.
- PIT-PD for the training borrowers is scored on the same data the model was fitted on.

## How to run

The notebook was written in 2019 on Python 3.7, and `requirements.txt` pins libraries from that time. Newer pandas, scikit-learn and seaborn releases changed APIs it uses.

```bash
git clone https://github.com/Shubh-kr/CreditRiskModelling.git
cd CreditRiskModelling
python3.7 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

[`credit_risk.txt`](credit_risk.txt) is the outline the case study follows.

## Background: what credit risk modelling estimates

- **Probability of default (PD):** how likely a borrower is to miss payments. This project models PD.
- **Loss given default (LGD):** how much of the exposure is lost if they do.
- **Exposure at default (EAD):** how much is owed at the moment of default.

Expected loss is PD × LGD × EAD. Here the capital calculation uses PD and the outstanding bill as the exposure, without a separate LGD estimate.
