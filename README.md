

!pip install imbalanced-learn

     
Requirement already satisfied: imbalanced-learn in /usr/local/lib/python3.11/dist-packages (0.13.0)
Requirement already satisfied: numpy<3,>=1.24.3 in /usr/local/lib/python3.11/dist-packages (from imbalanced-learn) (2.0.2)
Requirement already satisfied: scipy<2,>=1.10.1 in /usr/local/lib/python3.11/dist-packages (from imbalanced-learn) (1.15.3)
Requirement already satisfied: scikit-learn<2,>=1.3.2 in /usr/local/lib/python3.11/dist-packages (from imbalanced-learn) (1.6.1)
Requirement already satisfied: sklearn-compat<1,>=0.1 in /usr/local/lib/python3.11/dist-packages (from imbalanced-learn) (0.1.3)
Requirement already satisfied: joblib<2,>=1.1.1 in /usr/local/lib/python3.11/dist-packages (from imbalanced-learn) (1.5.1)
Requirement already satisfied: threadpoolctl<4,>=2.0.0 in /usr/local/lib/python3.11/dist-packages (from imbalanced-learn) (3.6.0)

# Load libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve

from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
     

# Loading data set
df = pd.read_csv("loan_data.csv")
     

df.head()

     
SK_ID_CURR	TARGET	NAME_CONTRACT_TYPE	CODE_GENDER	FLAG_OWN_CAR	FLAG_OWN_REALTY	CNT_CHILDREN	AMT_INCOME_TOTAL	AMT_CREDIT	AMT_ANNUITY	...	FLAG_DOCUMENT_18	FLAG_DOCUMENT_19	FLAG_DOCUMENT_20	FLAG_DOCUMENT_21	AMT_REQ_CREDIT_BUREAU_HOUR	AMT_REQ_CREDIT_BUREAU_DAY	AMT_REQ_CREDIT_BUREAU_WEEK	AMT_REQ_CREDIT_BUREAU_MON	AMT_REQ_CREDIT_BUREAU_QRT	AMT_REQ_CREDIT_BUREAU_YEAR
0	100002	1	Cash loans	M	N	Y	0	202500.0	406597.5	24700.5	...	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	1.0
1	100003	0	Cash loans	F	N	N	0	270000.0	1293502.5	35698.5	...	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0
2	100004	0	Revolving loans	M	Y	Y	0	67500.0	135000.0	6750.0	...	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0
3	100006	0	Cash loans	F	N	Y	0	135000.0	312682.5	29686.5	...	0.0	0.0	0.0	0.0	NaN	NaN	NaN	NaN	NaN	NaN
4	100007	0	Cash loans	M	N	Y	0	121500.0	513000.0	21865.5	...	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0	0.0
5 rows × 122 columns


#checking for Null Values
df.isnull().sum()
     
0
SK_ID_CURR	0
TARGET	0
NAME_CONTRACT_TYPE	0
CODE_GENDER	0
FLAG_OWN_CAR	0
...	...
AMT_REQ_CREDIT_BUREAU_DAY	534
AMT_REQ_CREDIT_BUREAU_WEEK	534
AMT_REQ_CREDIT_BUREAU_MON	534
AMT_REQ_CREDIT_BUREAU_QRT	534
AMT_REQ_CREDIT_BUREAU_YEAR	534
122 rows × 1 columns


dtype: int64

# Checking for Imbalance in target Column
target_counts = df['TARGET'].value_counts(normalize=True) * 100
print("Default rate (%):")
print(target_counts)

sns.countplot(data=df, x='TARGET')
plt.title("Distribution of TARGET (0 = Repaid, 1 = Defaulted)")
plt.show()

     
Default rate (%):
TARGET
0    92.158385
1     7.841615
Name: proportion, dtype: float64


# from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

X = df.drop('TARGET', axis=1)
y = df['TARGET']

# Encode categorical features
X = pd.get_dummies(X)

# Impute missing values with the mean
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X_imputed = imputer.fit_transform(X)
X_imputed = pd.DataFrame(X_imputed, columns=X.columns)


# Split for SMOTE
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, stratify=y, test_size=0.2, random_state=42)

smote = SMOTE(random_state=42)
# Corrected function definition and removed unnecessary parameters
def fit_resample(X, y):
  return smote.fit_resample(X, y)

X_train_bal, y_train_bal = fit_resample(X_train, y_train)

# Plot new distribution
sns.countplot(x=y_train_bal)
plt.title("Balanced TARGET after SMOTE")
plt.show()
     


# Scaling and Features

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)

     

# Building the deep learning model
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['Recall', 'AUC'])

model.fit(X_train_scaled, y_train_bal, epochs=10, batch_size=64, validation_split=0.2)

     
Epoch 1/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 9s 29ms/step - AUC: 0.6384 - Recall: 0.3852 - loss: 0.6815 - val_AUC: 0.0000e+00 - val_Recall: 0.4921 - val_loss: 0.7633
Epoch 2/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 1s 9ms/step - AUC: 0.8640 - Recall: 0.6132 - loss: 0.4507 - val_AUC: 0.0000e+00 - val_Recall: 0.7114 - val_loss: 0.5826
Epoch 3/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 1s 8ms/step - AUC: 0.9210 - Recall: 0.7556 - loss: 0.3526 - val_AUC: 0.0000e+00 - val_Recall: 0.8456 - val_loss: 0.4079
Epoch 4/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - AUC: 0.9538 - Recall: 0.8395 - loss: 0.2765 - val_AUC: 0.0000e+00 - val_Recall: 0.8702 - val_loss: 0.3633
Epoch 5/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 1s 8ms/step - AUC: 0.9670 - Recall: 0.8710 - loss: 0.2346 - val_AUC: 0.0000e+00 - val_Recall: 0.9281 - val_loss: 0.2457
Epoch 6/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 1s 11ms/step - AUC: 0.9795 - Recall: 0.9089 - loss: 0.1863 - val_AUC: 0.0000e+00 - val_Recall: 0.9439 - val_loss: 0.2131
Epoch 7/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 1s 10ms/step - AUC: 0.9858 - Recall: 0.9341 - loss: 0.1565 - val_AUC: 0.0000e+00 - val_Recall: 0.9456 - val_loss: 0.1746
Epoch 8/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - AUC: 0.9915 - Recall: 0.9539 - loss: 0.1197 - val_AUC: 0.0000e+00 - val_Recall: 0.9719 - val_loss: 0.1259
Epoch 9/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - AUC: 0.9946 - Recall: 0.9622 - loss: 0.0964 - val_AUC: 0.0000e+00 - val_Recall: 0.9719 - val_loss: 0.1026
Epoch 10/10
72/72 ━━━━━━━━━━━━━━━━━━━━ 1s 5ms/step - AUC: 0.9960 - Recall: 0.9684 - loss: 0.0833 - val_AUC: 0.0000e+00 - val_Recall: 0.9851 - val_loss: 0.0732
<keras.src.callbacks.history.History at 0x7b79ada99910>

# Evaluating Model - Sensitive (Recall) and AUC
loss, recall, auc = model.evaluate(X_test_scaled, y_test)
print(f"\nSensitivity (Recall): {recall:.4f}")
print(f"AUC: {auc:.4f}")

     
25/25 ━━━━━━━━━━━━━━━━━━━━ 0s 12ms/step - AUC: 0.5860 - Recall: 0.0180 - loss: 0.5918

Sensitivity (Recall): 0.0328
AUC: 0.6240

# ROC Curve
from sklearn.metrics import roc_curve, auc

y_pred_prob = model.predict(X_test_scaled).ravel()
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

     
25/25 ━━━━━━━━━━━━━━━━━━━━ 1s 12ms/step
