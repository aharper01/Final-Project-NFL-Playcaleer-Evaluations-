import numpy as np 
def normalize_numbers(arr):
  """
  Normalizes a two-dimensional array of numerical data so that all values
  are scaled between 0 and 1 using min-max normalization

  >>> normalize_numbers(np.array([[1,2,3,4],[5,6,7,8]]))
  array([[0.125, 0.25, 0.375, 0.5],[0.625, 0.75, 0.875, 1.]])
  """
  
  arr = np.asarray(arr, dtype=float)
  max_val = np.max(arr)
  min_val = np.min(arr)

  if max_val == min_val:
    return np.zeros_like(arr, dtype=float)

  if min_val >= 0:
    return arr / max_val
  return (arr - min_val) / (max_val - min_val)
