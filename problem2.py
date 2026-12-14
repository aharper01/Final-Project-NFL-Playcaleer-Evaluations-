#!/usr/bin/env python
# coding: utf-8

# # Data Cleaning & Exploratory Data Analysis (EDA) Exercise
# 
# Welcome! In this exercise, you will work with a real-world dirty dataset containing cafe sales records. Your goal is to clean the data and then perform exploratory data analysis to extract meaningful insights.
# 
# ## Dataset Description
# The dataset (`dirty_cafe_sales.csv`) contains information about transactions from a cafe. It includes the following columns:
# - `Transaction ID`: Unique identifier for each transaction
# - `Item`: Product purchased (e.g., Coffee, Cake, Cookie, Salad)
# - `Quantity`: Number of units purchased
# - `Price Per Unit`: Price for one unit of the item
# - `Total Spent`: Total amount spent on the transaction
# - `Payment Method`: How the customer paid (e.g., Credit Card, Cash, Digital Wallet)
# - `Location`: Whether the order was for takeaway or in-store
# - `Transaction Date`: Date of the transaction
# 
# The dataset is intentionally messy – it contains missing values, duplicates, incorrect data types, and inconsistent entries (like "ERROR" or "UNKNOWN"). Your job is to clean it up and then explore the data to find interesting patterns.

# In[ ]:


# Import necessary libraries
import pandas as pd
import numpy as np

# Set display options
pd.set_option('display.max_columns', None)

# Load the dataset (update the path if needed)
df = pd.read_csv("/kaggle/input/datasets/ahmedmohamed2003/cafe-sales-dirty-data-for-cleaning-training/dirty_cafe_sales.csv")

# Make a copy for safety
df_original = df.copy()


# ## Part 1: Initial Data Inspection
# 
# **Task 1.1** – Explore the data using the following methods:
# - Display the first 10 rows
# - Show a summary of the DataFrame (`.info()`)
# - Generate descriptive statistics for numeric columns (`.describe()`)
# 
# *Note: Pay attention to the data types and the values that look suspicious.*

# In[2]:


# Display the first 10 rows


# In[3]:


#Show a summary of the DataFrame (.info()


# **Task 1.2** – Check for duplicate rows. How many duplicates are there? Remove them and keep the first occurrence.

# In[4]:


# Your code here


# **Task 1.3** – Identify missing values.
# - Count missing values per column.
# - Calculate the total percentage of missing values in the entire dataset.

# In[5]:


# Your code here


# ## Part 2: Data Cleaning
# 
# Now it's time to fix the issues you discovered.
# 
# **Task 2.1 – Handle missing values**. Decide on a strategy for each column. For example:
# - Drop rows if the missing value is critical (e.g., `Transaction ID`).
# - Fill numeric columns with median or mean.
# - Fill categorical columns with mode or a placeholder like `'Unknown'`.
# 
# Apply your chosen strategies and verify that missing values are resolved.
# 
# Resources : https://medium.com/@heyamit10/techniques-to-pandas-impute-missing-values-993f64ad2132

# In[6]:


# Your code here


# **Task 2.2 – Fix incorrect data types**. Convert columns to appropriate types:
# - `Quantity` should be integer
# - `Price Per Unit` and `Total Spent` should be float
# - `Transaction Date` should be datetime
# 
# Be careful: Some values in `Total Spent` are the string `"ERROR"`. You need to decide how to handle those (e.g., recalculate from `Quantity` and `Price Per Unit`, or drop them).

# In[7]:


# Your code here


# **Task 2.3 – Standardize categorical values**. For columns `Payment Method` and `Location`, replace inconsistent values like `"UNKNOWN"` with something meaningful (e.g., `'Unknown'` or the mode). You may also group rare categories if needed.

# In[8]:


# Your code here


# **Task 2.4 – Create new features** (optional but useful for EDA):
# - Extract `Year`, `Month`, `Day of week` from `Transaction Date`.
# - If you recalculated `Total Spent`, verify that `Total Spent ≈ Quantity * Price Per Unit` (allow small rounding errors).

# In[9]:


# Your code here


# ## Part 3: Exploratory Data Analysis (EDA)
# 
# Now that the data is clean, answer the following questions using visualizations and summary statistics.
# 
# **Task 3.1 – What are the most popular items?**
# - Show the top 5 items by total quantity sold.
# - Show the top 5 items by total revenue (`Total Spent`).

# In[10]:


# Your code here


# **Task 3.2 – Sales by payment method and location**
# - Calculate total revenue per payment method. Which method brings the most income?
# - Calculate total revenue for `In-store` vs `Takeaway`. Does one dominate?

# In[11]:


# Your code here


# **Task 3.3 – Time trends**
# - Identify the day of week with highest average sales.
# - Is there any month with unusually low sales?

# In[12]:


# Your code here


# **Task 3.4 – Outlier detection**
# - Use a boxplot to check if `Quantity` or `Total Spent` contain extreme outliers.
# - If outliers exist, decide whether to keep, cap, or remove them (explain your reasoning).
# 
# Learning Resource : https://www.kaggle.com/code/rpsuraj/outlier-detection-techniques-simplified

# In[13]:


# Your code here


# **Task 3.5 – Correlation analysis**
# - Compute the correlation matrix between numeric columns (e.g., `Quantity`, `Price Per Unit`, `Total Spent`).
# - What relationships stand out?

# In[14]:


# Your code here


# ## Part 4: Summary & Insights
# 
# **Task 4.1** – Write a short summary (3-5 bullet points) of the most interesting findings from your analysis. Include at least one actionable business recommendation based on the data.

# In[15]:


# Your written summary (in a markdown cell)

