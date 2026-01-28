# -*- coding: utf-8 -*-
"""
Created on Wed Aug 27 16:10:26 2025

@author: Ami
"""

# Chapter 6 Data Structure and AdvancedFeatures in Python

# list: An ordered, mutable collection that can store mixed data types. 
nums = [10, 20, 30]
nums.append(40)
print(nums) 

# tupple: An ordered, immutable collection that works faster than lists, used for fixed data.
coords = (10, 20)

# Sets: Unordered, mutable, unique elements only.
items = {1, 2, 3, 3}
print(items)

# Dictionaries: Key-value pairs (like hash maps), Keys are unique, values can be anything

student = {"name": "Alex", "age": 21,}
print(student)

# Stack: LIFO (Last In, First Out).

stack = []
stack.append(10)
stack.append(20)
print(stack.pop())

# Queue: FIFO (First In, First Out).

from collections import deque
A = deque([1, 2, 3])
print(A)
A.append(4)
print(A)
print(A.popleft())
print(A)
A.append(9)
print(A)
print(A.popleft())
print(A)
A.append(5)
print(A)
print(A.popleft())
print(A)

# List Comprehension: Create a list written in [].
# Example: square all numbers
nums = [1, 2, 3, 4]
squares = [x**2 for x in nums]
print(squares)   # [1, 4, 9, 16]

# Set Comprehension: Creates a set (unordered, unique values).
# Example: square numbers but remove duplicates
nums = [1, 2, 2, 3]             # list in []
sq_set = {x**2 for x in nums}   # set in {}
print(sq_set)

