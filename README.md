# 04_ibm_hr_attrition_train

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
