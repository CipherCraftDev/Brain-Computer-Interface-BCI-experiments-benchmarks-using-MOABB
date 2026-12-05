from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.pipeline import make_pipeline
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

print("Loading dataset for Confusion Matrix visualization...")
# 1. Load data for Subject 1
dataset = BNCI2014_001()
dataset.subject_list = [1]
paradigm = MotorImagery(n_classes=4)
X, y, metadata = paradigm.get_data(dataset=dataset)

# 2. Split data into training and test sets for Subject 1
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Train the baseline pipeline (CSP + LDA)
print("Training CSP + LDA model...")
pipeline = make_pipeline(
    CSP(n_components=4), 
    LDA()
)
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

# 4. Compute normalized confusion matrix (classes: Left hand, Right hand, Foot, Tongue)
cm = confusion_matrix(y_test, y_pred, normalize='true')
class_labels = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']

# 5. Plot and save the confusion matrix
plt.figure(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
disp.plot(cmap=plt.cm.Blues, values_format='.2f', ax=plt.gca(), colorbar=True)

plt.title("Normalized Confusion Matrix (Subject 1)")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")

# Save image for your proposal draft
plt.savefig("confusion_matrix_plot.png", dpi=300, bbox_inches="tight")
plt.show()
print("Success! Saved as 'confusion_matrix_plot.png' in your BCI folder.")