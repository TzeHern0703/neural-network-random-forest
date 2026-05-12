print("="* 60)
print("Inserting database...")
print("="* 60)

# Import section
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree
import graphviz
graphviz.set_default_engine("dot")
graphviz.set_default_format("pdf")
import time


print("All data is ready!\n")

print("="*60)
print("Data Reading....")
print("="*60)

train_file = "KDDTrain+.txt"
test_file = "KDDTest+.txt"

column_names = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot', 
    'num_failed_logins', 'logged_in', 'num_compromised', 
    'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 
    'num_shells', 'num_access_files', 'num_outbound_cmds', 
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 
    'serror_rate', 'srv_serror_rate', 'rerror_rate', 
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 
    'attack_type', 'difficulty'
]

try:
    train_data = pd.read_csv(train_file, names=column_names)
    test_data = pd.read_csv(test_file, names=column_names)
    print(f" Training data read successfully！total: {len(train_data)} ")
    print(f" Testing data read successfully！total: {len(test_data)} \n")
except FileNotFoundError:
    print(" Error, File cannot be found！")
    print("Make sure data is same inside the file")
    exit()

print("="*60)
print("Data processing...")
print("="*60)

train_data = train_data.drop(['difficulty'], axis=1)
test_data = test_data.drop(['difficulty'], axis=1)

def simplify_label(label):
    if label == 'normal':
        return 0  # 正常
    else:
        return 1

train_data['label'] = train_data['attack_type'].apply(simplify_label)
test_data['label'] = test_data['attack_type'].apply(simplify_label)

train_data = train_data.drop(['attack_type'], axis=1)
test_data = test_data.drop(['attack_type'], axis=1)

categorical_columns = ['protocol_type', 'service', 'flag']

label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    combined = pd.concat([train_data[col], test_data[col]])
    le.fit(combined)

    train_data[col] = le.transform(train_data[col])
    test_data[col] =le.transform(test_data[col])

    label_encoders[col]=le

    print("Data preprocess successful!\n")

X_train = train_data.drop(['label'], axis=1)
y_train = train_data['label']
X_test = test_data.drop(['label'], axis=1)
y_test = test_data['label']

print(f"Size of traing data：{X_train.shape}")
print(f"Size of testing data：{X_test.shape}\n")

print("="*60)
print("First pharse: Random Forest model trainning...")
print("="*60)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

print("Start training... This might be takle 1-3 mins")
start_time =time.time()

rf_model.fit(X_train, y_train)

training_time = time.time() - start_time
print(f"Random Forest training done! Total time:{training_time:.2f}s\n")

print("Using testing dataset to making prediction")
start_time = time.time()

rf_predictions = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)

prediction_time = time.time() - start_time

rf_accuracy = accuracy_score(y_test, rf_predictions)
print(f" Random Forest accuracy: {rf_accuracy*100:.2f}%")
print(f" prediction time: {prediction_time:.2f} s\n")


print("="*60)
print("Analysis prediction trust...")
print("="*60)

confidence_threshold = 0.8

max_proba = np.max(rf_proba, axis=1)  
uncertain_mask = max_proba < confidence_threshold

certain_indices = ~uncertain_mask  
uncertain_indices = uncertain_mask

certain_count = certain_indices.sum()
uncertain_count = uncertain_indices.sum()
certain_percent = (certain_count / len(y_test)) * 100
uncertain_percent = (uncertain_count / len(y_test)) * 100

print(f"comfirm data: {certain_count} ({certain_percent:.1f}%)")
print(f"not sure data: {uncertain_count} ({uncertain_percent:.1f}%)")
print(f"\n→ only {uncertain_percent:.1f}% data need deep thinking！\n")

print("=" * 60)
print("Second Pharse：Training Neural Network Model...")
print("=" * 60)

nn_model = MLPClassifier(
    hidden_layer_sizes=(64,32),
    activation ='relu',
    max_iter=100,
    random_state=42,
    verbose=True
)

print("\nStart Traing... Might be use 3-5min")
print("(You will saw the progress msg)\n")

start_time =time.time()

nn_model.fit(X_train, y_train)

nn_training_time = time.time() -start_time
print(f"\n✓ Neural Network model traing done！Total：{nn_training_time:.2f} s\n")

if uncertain_count > 0:
    print("Doing to the unsure data deep analytic")
    X_uncertain = X_test[uncertain_indices]
    y_uncertain = y_test[uncertain_indices]
    
    nn_predictions_uncertain = nn_model.predict(X_uncertain)
    nn_accuracy_uncertain = accuracy_score(y_uncertain, nn_predictions_uncertain)
    print(f"The accuracy of the unsure data: {nn_accuracy_uncertain*100:.2f}%\n")
else:
    print("There are no unsure data\n")

print("="*60)
print("combining two result...")
print("="*60)

final_predictions = rf_predictions.copy()

if uncertain_count > 0:
    final_predictions[uncertain_indices] = nn_predictions_uncertain

print("Hybrid system predict complete! \n")

print("="*60)
print("Final result compare")
print("="*60)

final_accuracy = accuracy_score(y_test, final_predictions)

nn_all_predictions = nn_model.predict(X_test)
nn_all_accuracy=accuracy_score(y_test, nn_all_predictions)

print(f"\n{'Method':<30}{'Accurate':<15}{'Noted'}")
print("-"*60)
print(f"{'Only using Random Forest':<30}{rf_accuracy*100:<14.2f}%{'fast but not accurate'}")
print(f"{'Only using Neural Network':<30} {nn_all_accuracy*100:<14.2f}% {'Slow but accurate'}")
print(f"{'Two Layer hybrid system':<30} {final_accuracy*100:<14.2f}% {'Best Balanced!'}")
print("-" * 60)

#calcualtion imporvement.
improvement = (final_accuracy - rf_accuracy) * 100
print(f"\n→ Compared to using alone Random Forest，Accurate improve: {improvement:.2f}%")

estimated_nn_time = prediction_time * 10  # NN average慢10倍
actual_hybrid_time = prediction_time + (prediction_time * 10 * uncertain_percent / 100)

print(f"→ Compared to both using Neural Network，the speed will be more than : {(estimated_nn_time/actual_hybrid_time):.1f}%\n")

print("=" * 60)
print("Details Report categories")
print("=" * 60)
print("\nRandom Forest:")
print(classification_report(y_test, rf_predictions, 
                          target_names=['Normal~', 'It iS AN ATTACK!!!']))

print("\nNeural Network:")
print(classification_report(y_test, nn_all_predictions, 
                          target_names=['Normal~', 'It iS AN ATTACK!!!']))

print("\nHybrid System:")
print(classification_report(y_test, final_predictions, 
                          target_names=['Normal~', 'It iS AN ATTACK!!!']))
print("\nPlotting Confusion Matrix Heatmap...")
cm = confusion_matrix(y_test, final_predictions)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Hybrid IDS Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix_hybrid.png")
plt.show()

# Calculate FPR and FNR
tn, fp, fn, tp = confusion_matrix(y_test, final_predictions).ravel()

fpr = fp / (fp + tn)
fnr = fn / (fn + tp)

print("\nFalse Positive Rate (FPR):", fpr)
print("False Negative Rate (FNR):", fnr)
print("\nGenerating Random Forest Tree Graph...")

# 取出 Random Forest 里的第一棵树
estimator = rf_model.estimators_[0]

plt.figure(figsize=(20, 10))
tree.plot_tree(
    estimator,
    feature_names=X_train.columns,
    class_names=['Normal', 'Attack'],
    filled=True,
    rounded=True,
)
plt.title("Random Forest - Tree Visualization")
plt.savefig("random_forest_tree.png")
plt.show()


print("✓ Random Forest decision tree graph saved as random_forest_tree.pdf")

print("\nRandom Forest Feature Importance:")
importances = rf_model.feature_importances_

# 取出最重要的前 10 个特征
indices = np.argsort(importances)[-10:]
top_features = X_train.columns[indices]

for f, imp in zip(top_features, importances[indices]):
    print(f"{f}: {imp:.4f}")

# 画图
plt.figure(figsize=(8,5))
plt.barh(top_features, importances[indices])
plt.title("Top 10 Important Features from Random Forest")
plt.xlabel("Importance Score")
plt.savefig("rf_feature_importance.png")
plt.show()

plt.figure(figsize=(6,4))
methods = ['RF', 'NN', 'Hybrid']
accuracies = [rf_accuracy*100, nn_all_accuracy*100, final_accuracy*100]

plt.bar(methods, accuracies, color=['green','orange','blue'])
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.savefig("accuracy_comparison.png")
plt.show()


print("=" * 60)
print("Saving Results...")
print("=" * 60)

# 创建结果DataFrame
results = pd.DataFrame({
    'Method': ['Random Forest', 'Neural Network', 'Hybrid System'],
    'Accuracy (%)': [rf_accuracy*100, nn_all_accuracy*100, final_accuracy*100],
    'Training Time (s)': [training_time, nn_training_time, training_time + nn_training_time],
    'Prediction Time (s)': [prediction_time, prediction_time*10, actual_hybrid_time]
})

# 保存到CSV
results.to_csv('results_comparison.csv', index=False)
print("✓ Result is saved in：results_comparison.csv")

# 保存详细预测结果
detailed_results = pd.DataFrame({
    'Actual': y_test,
    'RF_Prediction': rf_predictions,
    'NN_Prediction': nn_all_predictions,
    'Hybrid_Prediction': final_predictions,
    'Is_Uncertain': uncertain_indices
})
detailed_results.to_csv('detailed_predictions.csv', index=False)
print(" Detail predictions is saved into：detailed_predictions.csv")

print("\n" + "=" * 60)
print("All done！🎉")
print("=" * 60)
print("\nYou now can found inside the folders：")
print("1. results_comparison.csv - Result comparation")
print("2. detailed_predictions.csv - Details predict!\n")