import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import EqOddsPostprocessing


def load_and_prepare_data():
    """Fetches the German Credit dataset automatically and encodes it for AIF360."""
    print("Downloading/loading dataset from OpenML...")
    raw = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
    df = raw.frame.copy()

    # Extract binary protected attribute: 1.0 = Male (Privileged), 0.0 = Female (Unprivileged)
    df["sex"] = df["personal_status"].astype(str).str.startswith("male").astype(float)
    df = df.drop(columns=["personal_status"])

    # Extract binary target label: 1.0 = Good Credit / Approved, 0.0 = Bad Credit / Rejected
    df["credit"] = (df["class"].astype(str) == "good").astype(float)
    df = df.drop(columns=["class"])

    # One-hot encode categorical columns into numeric features
    df_encoded = pd.get_dummies(df, drop_first=True, dtype=float)

    # Wrap DataFrame into AIF360 BinaryLabelDataset
    dataset = BinaryLabelDataset(
        favorable_label=1.0,
        unfavorable_label=0.0,
        df=df_encoded,
        label_names=["credit"],
        protected_attribute_names=["sex"]
    )
    return dataset


def evaluate_fairness(true_ds, pred_ds, unpriv_groups, priv_groups, stage_name):
    """Computes accuracy and core group fairness metrics."""
    metric = ClassificationMetric(
        true_ds,
        pred_ds,
        unprivileged_groups=unpriv_groups,
        privileged_groups=priv_groups
    )
    return {
        "Stage": stage_name,
        "Accuracy": round(accuracy_score(true_ds.labels, pred_ds.labels), 4),
        "Stat_Parity_Diff": round(metric.statistical_parity_difference(), 4),
        "Disparate_Impact": round(metric.disparate_impact(), 4),
        "Equal_Opp_Diff": round(metric.equal_opportunity_difference(), 4),
        "Avg_Odds_Diff": round(metric.average_odds_difference(), 4),
    }


def main():
    privileged_groups = [{"sex": 1.0}]
    unprivileged_groups = [{"sex": 0.0}]

    # 1. Load & split dataset (70% train, 30% test)
    dataset = load_and_prepare_data()
    train_ds, test_ds = dataset.split([0.7], shuffle=True, seed=42)

    # Standardize continuous/encoded features (keep protected attribute 'sex' intact)
    scaler = StandardScaler()
    prot_idx = train_ds.feature_names.index("sex")
    scale_cols = [i for i in range(train_ds.features.shape[1]) if i != prot_idx]

    train_ds.features[:, scale_cols] = scaler.fit_transform(train_ds.features[:, scale_cols])
    test_ds.features[:, scale_cols] = scaler.transform(test_ds.features[:, scale_cols])

    audit_results = []

    # ---------------------------------------------------------
    # 2. Baseline Classifier (No Bias Mitigation)
    # ---------------------------------------------------------
    base_clf = LogisticRegression(solver="liblinear", random_state=42)
    base_clf.fit(train_ds.features, train_ds.labels.ravel())

    test_pred_base = test_ds.copy()
    test_pred_base.labels = base_clf.predict(test_ds.features).reshape(-1, 1)
    test_pred_base.scores = base_clf.predict_proba(test_ds.features)[:, 1].reshape(-1, 1)

    audit_results.append(
        evaluate_fairness(test_ds, test_pred_base, unprivileged_groups, privileged_groups, "1. Baseline")
    )

    # ---------------------------------------------------------
    # 3. Pre-Processing Mitigation: Reweighing
    # ---------------------------------------------------------
    rw = Reweighing(
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups
    )
    train_rw = rw.fit_transform(train_ds)

    rw_clf = LogisticRegression(solver="liblinear", random_state=42)
    rw_clf.fit(
        train_rw.features,
        train_rw.labels.ravel(),
        sample_weight=train_rw.instance_weights
    )

    test_pred_rw = test_ds.copy()
    test_pred_rw.labels = rw_clf.predict(test_ds.features).reshape(-1, 1)
    test_pred_rw.scores = rw_clf.predict_proba(test_ds.features)[:, 1].reshape(-1, 1)

    audit_results.append(
        evaluate_fairness(test_ds, test_pred_rw, unprivileged_groups, privileged_groups, "2. Reweighing")
    )

    # ---------------------------------------------------------
    # 4. Post-Processing Mitigation: Equalized Odds
    # ---------------------------------------------------------
    # Split test set into validation (to fit post-processor) and holdout evaluation
    val_ds, eval_ds = test_ds.split([0.5], shuffle=True, seed=42)

    val_pred = val_ds.copy()
    val_pred.labels = rw_clf.predict(val_ds.features).reshape(-1, 1)
    val_pred.scores = rw_clf.predict_proba(val_ds.features)[:, 1].reshape(-1, 1)

    eval_pred = eval_ds.copy()
    eval_pred.labels = rw_clf.predict(eval_ds.features).reshape(-1, 1)
    eval_pred.scores = rw_clf.predict_proba(eval_ds.features)[:, 1].reshape(-1, 1)

    eq_odds = EqOddsPostprocessing(
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
        seed=42
    )
    eq_odds.fit(val_ds, val_pred)
    eval_pred_post = eq_odds.predict(eval_pred)

    audit_results.append(
        evaluate_fairness(
            eval_ds, eval_pred_post, unprivileged_groups, privileged_groups, "3. Reweighing + EqOdds"
        )
    )

    # Print Audit Comparison Table
    report_df = pd.DataFrame(audit_results)
    print("\n================ BIAS AUDIT REPORT ================")
    print(report_df.to_string(index=False))
    print("===================================================\n")

    # ---------------------------------------------------------
    # 5. SHAP Explanations for Individual Stakeholder Decisions
    # ---------------------------------------------------------
    X_train_df = pd.DataFrame(train_ds.features, columns=train_ds.feature_names)
    X_eval_df = pd.DataFrame(eval_ds.features, columns=eval_ds.feature_names)

    explainer = shap.LinearExplainer(rw_clf, X_train_df)
    shap_values = explainer(X_eval_df)

    # Find the first rejected female (unprivileged) applicant in eval_ds
    rejected_unpriv_indices = np.where(
        (eval_ds.protected_attributes.ravel() == 0.0) &
        (eval_pred_post.labels.ravel() == 0.0)
    )[0]

    target_idx = int(rejected_unpriv_indices[0]) if len(rejected_unpriv_indices) > 0 else 0
    print(f"Generating SHAP explanation for Evaluation Applicant #{target_idx} (Decision: Rejected)...")

    # Print top 5 features driving this individual rejection in terminal
    applicant_shap = pd.Series(shap_values.values[target_idx], index=eval_ds.feature_names)
    top_factors = applicant_shap.reindex(applicant_shap.abs().sort_values(ascending=False).index).head(5)
    print("\nTop 5 Feature Contributions (Negative = Pushed Toward Rejection):")
    for feat, val in top_factors.items():
        print(f"  {feat:<30}: {val:+.4f}")

    # Save Waterfall Plot as PNG for report/presentation
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[target_idx], max_display=10, show=False)
    plt.title(f"SHAP Decision Explanation - Applicant #{target_idx}")
    plt.tight_layout()
    plt.savefig("shap_decision_explanation.png", dpi=300, bbox_inches="tight")
    print("\nSaved SHAP waterfall chart to 'shap_decision_explanation.png'")
    plt.show()


if __name__ == "__main__":
    main()