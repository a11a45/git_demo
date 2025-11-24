# 泰坦尼克号数据集 - 数据质量检验与特征工程实践
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 数据加载
df = pd.read_csv('titanic.csv')  
print(f"原始数据形状: {df.shape}")
print(df.head(5))

# 2. 数据质量检验
## 2.1 缺失值分析
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100
missing_df = pd.DataFrame({'缺失数量': missing, '缺失百分比': missing_percent}).sort_values('缺失数量', ascending=False)
print("\n缺失值分布:")
print(missing_df[missing_df['缺失数量'] > 0])

## 2.2 异常值识别（IQR 算法）
def detect_outliers(data, col):
    Q1, Q3 = data[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

lower_fare, upper_fare = detect_outliers(df, 'Fare')
outliers = df[(df['Fare'] < lower_fare) | (df['Fare'] > upper_fare)]
print(f"\nFare 异常值数量: {len(outliers)} (占比 {len(outliers)/len(df)*100:.2f}%)")

# 3. 数据清洗
df_clean = df.copy()
## 3.1 缺失值处理
df_clean['Cabin'] = df_clean['Cabin'].fillna('Unknown')  # 高缺失率特征填充为新类别
df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())  # 数值型用中位数填充
df_clean['Embarked'] = df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0])  # 类别型用众数填充

## 3.2 异常值处理（截断法）
df_clean['Fare'] = np.where(df_clean['Fare'] > upper_fare, upper_fare, df_clean['Fare'])

# 4. 特征工程
## 4.1 特征分类
categorical_features = ['Sex', 'Embarked', 'Cabin', 'Pclass']
numerical_features = ['Age', 'Fare']

## 4.2 编码与标准化
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),  # 数值特征标准化
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)  # 分类特征独热编码
    ])

# 应用预处理
X_processed = preprocessor.fit_transform(df_clean[categorical_features + numerical_features])

# 生成特征名称
cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
all_features = np.concatenate([numerical_features, cat_names])

# 构建最终数据集
df_final = pd.DataFrame(X_processed, columns=all_features, index=df_clean.index)
df_final['Survived'] = df_clean['Survived']  # 添加目标变量

print(f"\n处理后数据形状: {df_final.shape}")
print(df_final.head(3))

# 5. 可视化对比（预处理前后）
plt.figure(figsize=(12, 5))

# Age 分布对比
plt.subplot(1, 2, 1)
plt.hist(df_clean['Age'], bins=20, alpha=0.7, label='原始', color='blue')
plt.hist(df_final['Age'], bins=20, alpha=0.7, label='标准化后', color='red')
plt.title('Age 分布对比')
plt.legend()

# Fare 分布对比
plt.subplot(1, 2, 2)
plt.hist(df_clean['Fare'], bins=20, alpha=0.7, label='异常值处理后', color='green')
plt.hist(df_final['Fare'], bins=20, alpha=0.7, label='标准化后', color='orange')
plt.title('Fare 分布对比')
plt.legend()

plt.tight_layout()
plt.show()

# 6. 特征有效性校验
## 校验 Sex 编码一致性
male_original = df_clean[df_clean['Sex'] == 'male'].index
male_encoded = df_final.loc[male_original, 'Sex_male']
print(f"\nSex 编码一致性: {'通过' if np.allclose(male_encoded, 1) else '失败'}")

## 校验标准化效果
print(f"\nAge 标准化后 - 均值: {df_final['Age'].mean():.6f}, 标准差: {df_final['Age'].std():.6f}")

# 7. 数据质量报告（关键结论）
report = f"""
泰坦尼克号数据集处理报告
1. 原始数据: {df.shape[0]} 行 × {df.shape[1]} 列
2. 主要问题: 
   - 缺失值：Cabin(77.10%)、Age(19.87%)、Embarked(0.22%)
   - 异常值：Fare 存在 {len(outliers)} 个异常值
3. 处理方案:
   - 缺失值：分类特征填充新类别/众数，数值特征填充中位数
   - 异常值：Fare 采用截断法处理
   - 特征工程：独热编码（分类特征）+ 标准化（数值特征）
4. 最终结果: {df_final.shape[0]} 行 × {df_final.shape[1]} 列，数据质量达标
"""
print("\n" + "="*50)
print(report)