# 04_ibm_hr_attrition_train

## Dataset

We used the **IBM HR Analytics Employee Attrition** dataset

**Features (30 after cleanup), roughly grouped:**
- **Personal:** Age, Gender, MaritalStatus, Education, EducationField, DistanceFromHome
- **Job:** Department, JobRole, JobLevel, BusinessTravel, OverTime
- **Pay:** MonthlyIncome, HourlyRate, DailyRate, MonthlyRate, PercentSalaryHike, StockOptionLevel
- **Tenure:** TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked, TrainingTimesLastYear
- **Satisfaction and ratings (1–4 scales):** JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction, WorkLifeBalance, JobInvolvement, PerformanceRating

**Class imbalance:** Only 201 of the 1,249 employees left (about 16%). Because of that, a model that predicts "nobody leaves" would still be 84% accurate while catching zero leavers. So we evaluate with recall, precision, and ROC-AUC/PR-AUC, not accuracy.

**Dropped columns:**
- `EmployeeCount`, `StandardHours`, `Over18` have the same value in every row, so they carry no information
- `EmployeeNumber` is just an ID, and the model could end up memorizing it

**Data split:** We used a stratified 80/20 split on `Attrition` (999 training rows, 250 validation rows, `random_state=42`), which keeps the 16% attrition rate the same in both sets. All preprocessing is fit on the training data only, so nothing leaks in from the validation set.

The tuned RBF SVM with basic preprocessing performed best. Its training cross-validation AP rose from 0.5881 to 0.6115 after tuning. The tuned basic Logistic Regression scored 0.5904. Adding engineered features, PCA, or both did not improve either finalist over its basic setup at the settings tested.

On validation, the SVM caught 29 of 40 employees who left. It missed 11 and incorrectly flagged 48 employees who stayed. Its validation AP was 0.6543, ROC-AUC was 0.8527, recall was 72.5%, and precision was 37.7%. This was the held-out validation evaluation.

The fairness audit showed where the errors were concentrated. The original SVM incorrectly flagged 48.6% of under-30 employees who stayed, compared with 12.5% of those aged 30–39. It caught 8 of 8 leavers recorded as Female and 21 of 32 recorded as Male. With only eight leavers in the first group, one missed prediction would change its recall by 12.5 percentage points.

## Contributions

**Vincent Nguyen (Lead)**
- Coordinated the team and kept the project on track
- Handled the train/test data split during preprocessing
- Wrote the problem statement, proposed solution, and data split slides for the presentation

**Thanish Hemika Arul Kumar (Data Engineer)**
- Built the data preprocessing in `CMPE188_Project_IBM_HR_Attrition_Hemika.ipynb`
- Feature engineering: created 5 new features (TotalSatisfaction, YearsPerCompany, IncomePerJobLevel, BurnoutRisk, ManagerShare)
- Feature selection: removed 3 noise columns with almost no link to attrition (DailyRate, HourlyRate, MonthlyRate)
- Built a leak-free scikit-learn pipeline: StandardScaler for 25 number columns and OneHotEncoder for 7 text columns, fit on training data only
- Built 3 reusable pipelines for model comparison: feature engineering only, PCA only, and feature engineering + PCA
- Compared the pipelines with 5-fold cross-validation (ROC-AUC, recall)
- Created and presented the data preprocessing slides
- AI use: used Claude to help write and explain the preprocessing code

**Jeriel Zhi Hao Goh (ML Engineer)**
I built and evaluated the attrition models, then investigated how their errors differed across employee groups.
- Model comparison and tuning. I built pipelines for Logistic Regression, Random Forest, Gradient Boosting, CatBoost, and an RBF SVM. I compared them on the same five training folds and tuned each model using average precision (AP). About 16% of employees left, so AP helped evaluate how well the models ranked leavers in an imbalanced dataset.
- Feature engineering and PCA. I tested the two finalists, RBF SVM and Logistic Regression, with four input setups: basic preprocessing, engineered features, PCA, and engineered features plus PCA.
- Validation and error analysis. I evaluated the selected SVM on 250 held-out validation employees and used the confusion matrix to show how many leavers it caught, how many it missed, and how many employees it flagged incorrectly.
- Fairness audit and mitigation. I measured recall and false-positive rates by recorded gender and age band. I then retrained the SVM twice, removing Gender in one run and Age in the other, to see how each change affected subgroup error gaps and overall ranking performance.
