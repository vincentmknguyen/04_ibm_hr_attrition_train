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
