from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from moabb.evaluations import CrossSubjectEvaluation
from moabb.datasets.preprocessing import EuclideanAlignment
from sklearn.pipeline import make_pipeline
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 1. Load Dataset 2a (All 9 Subjects for a complete study)
dataset = BNCI2014_001()
dataset.subject_list = list(range(1, 10))  # Subjects 1 through 9

# 2. Define the Motor Imagery paradigm (4 classes)
paradigm = MotorImagery(n_classes=4)

# 3. Define an expanded suite of pipelines to compare
pipelines = {
    "CSP + LDA (Baseline)": make_pipeline(
        CSP(n_components=6),  # Increased components for 4 classes
        LDA()
    ),
    "EA + CSP + LDA": make_pipeline(
        EuclideanAlignment(),
        CSP(n_components=6),
        LDA()
    ),
    "EA + Tangent Space + LR": make_pipeline(
        EuclideanAlignment(),
        Covariances(estimator='lwf'), # Ledoit-Wolf covariance estimation
        TangentSpace(metric='riemann'),
        LogisticRegression(solver='lbfgs', max_iter=1000)
    )
}

# 4. Set up Cross-Subject evaluation (Leave-One-Subject-Out)
evaluation = CrossSubjectEvaluation(
    paradigm=paradigm,
    datasets=[dataset],
    overwrite=True
)

# 5. Run evaluation across all pipelines
print("Running rigorous cross-subject evaluation across all 9 subjects...")
results = evaluation.process(pipelines)

# Save raw results for statistical analysis in your paper
results.to_csv("moabb_comprehensive_results.csv", index=False)
print("Results saved to 'moabb_comprehensive_results.csv'")

# 6. Print statistical summary (Mean & Std per pipeline)
summary = results.groupby('pipeline')['score'].agg(['mean', 'std'])
print("\n--- Performance Summary ---")
print(summary)

# 7. Plot and save the comprehensive comparison chart
plt.figure(figsize=(12, 6))
sns.barplot(x="subject", y="score", hue="pipeline", data=results, palette="muted")
plt.title("Cross-Subject Generalization: Baseline vs. EA + CSP vs. Riemannian Tangent Space")
plt.xlabel("Subject ID")
plt.ylabel("Classification Accuracy")
plt.ylim(0, 1.0)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

plt.savefig("comprehensive_pipeline_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
print("Comprehensive plot saved successfully!")