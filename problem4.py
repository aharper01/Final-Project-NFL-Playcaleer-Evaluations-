import os
import pandas as pd
import kagglehub

def clean_and_analyze_titanic():
    """
    Downloads the Titanic dataset using kagglehub, cleans missing data,
    saves cleaned_titanic.csv, and prints average age statistics.

    >>> clean_and_analyze_titanic() # doctest: +ELLIPSIS
    Percent missing Age: ...%
    Percent missing Cabin: ...%
    Averages:
    Overall:...
    Survivors:...
    Class 1:...
    Class 2:...
    Class 3:...
    """

# Download latest dataset version from Kaggle
    dir_path = kagglehub.dataset_download("yasserh/titanic-dataset")
    csv_path = os.path.join(dir_path, "Titanic-Dataset.csv")
    df = pd.read_csv(csv_path)


#  find the misisng data percentage
    print('Percent missing Age:' + str(df['Age'].isna().mean() * 100) + '%')
    print('Percent missing Cabin: ' + str(df['Cabin'].isna().mean() * 100) + '%')

# cleaning up data
    df_cleaned = df.drop(columns=['Cabin'], errors='ignore')
    df_cleaned['Age'] = df_cleaned['Age'].fillna(df_cleaned['Age'].median())
    df_cleaned.to_csv('cleaned_titanic.csv', index=False)

# filling on the blank
    overall_average = df_cleaned['Age'].mean()
    survivors = df[df_cleaned['Survived'] ==1] 

    survivor_average = survivors['Age'].mean()
    survivor_average_class1 = survivors[survivors['Pclass'] == 1]['Age'].mean()
    survivor_average_class2 = survivors[survivors['Pclass'] == 2]['Age'].mean()
    survivor_average_class3 = survivors[survivors['Pclass'] == 3]['Age'].mean()

    print('Averages:')
    print('Overall:' + str(overall_average))
    print('Survivors:' + str(survivor_average))
    print('Class 1:' + str(survivor_average_class1))
    print('Class 2:' + str(survivor_average_class2))
    print('Class 3:' + str(survivor_average_class3))


