import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load your saved results
results = pd.read_csv("moabb_comprehensive_results.csv")

# Set global plotting style for professional look
sns.set_theme(style="whitegrid")

# --- CHART 1: Distribution Box Plot (Overall Cohort Comparison) ---
plt.figure(figsize=(8, 5))
sns.boxplot(x="pipeline", y="score", data=results, palette="Set2", width=0.4, showcaps=True)
sns.stripplot(x="pipeline", y="score", data=results, color="black", alpha=0.6, jitter=0.2, size=6)
plt.title("Overall Pipeline Performance Distribution (All Subjects)", fontsize=14, fontweight='bold')
plt.xlabel("Pipeline", fontsize=12)
plt.ylabel("Classification Accuracy", fontsize=12)
plt.ylim(0, 1.0)
plt.tight_layout()
plt.savefig("pipeline_boxplot.png", dpi=300)
plt.show()

# --- CHART 2: Subject vs Pipeline Heatmap ---
plt.figure(figsize=(10, 6))
# Pivot data to create a Subject (rows) vs Pipeline (columns) matrix
pivot_df = results.pivot_table(index="subject", columns="pipeline", values="score")
sns.heatmap(pivot_df, annot=True, cmap="YlGnBu", fmt=".3f", linewidths=.5, cbar_kws={'label': 'Accuracy'})
plt.title("Subject-Wise Accuracy Matrix Heatmap", fontsize=14, fontweight='bold')
plt.xlabel("Pipeline", fontsize=12)
plt.ylabel("Subject ID", fontsize=12)
plt.tight_layout()
plt.savefig("pipeline_heatmap.png", dpi=300)
plt.show()

# --- TEXT REPORT: Quick Statistical Breakdown ---
print("\n========== AUTOMATED REPORT SUMMARY ==========")
summary_stats = results.groupby('pipeline')['score'].agg(['mean', 'median', 'std', 'min', 'max'])
print(summary_stats.to_string())
print("==============================================")