# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 17:02:41 2025

@author: Ami
"""
# 7.1.3	POP Code Demo

# POP style: student data handled separately
student_name = "Anita"
student_age = 22

def display_student(name, age):
    print(f"Name: {name}, Age: {age}")

display_student(student_name, student_age)


















# 7.1.4	Class & Object

# Defining a simple class
class Student:
    # Constructor (__init__) for initialization
    # __init__ initializes data when object is created.
    def __init__(self, name, age):  
        self.name = name    # instance variable
    # self refers to the current object instance.  
        self.age = age
    
    # Method
    def display(self):
        print(f"Student Name: {self.name}, Age: {self.age}")

# Creating objects
s1 = Student("Anita", 22)
s2 = Student("Rahul", 24)

# Using methods
s1.display()
s2.display()

'''
Class: Student === class definition. It includes:

A constructor (__init__ method) to initialize instance variables (name and age).
A method (display) to print the student's details.

The class outlines what every student object will have (name and age) and 
what it can do (display information).
'''


class Car:
    # Constructor (__init__) for initialization
    # __init__ initializes data when object is created.
    def __init__(self, brand, model):  
        self.brand = brand    # instance variable
    # self refers to the current object instance.  
        self.model = model
    
    # Method
    def display(self):
        print(f"Car Brand: {self.brand}, Model: {self.model}")

# Creating objects
s1 = Car("Maruti", "Zen")
s2 = Car("Honda", "Elevate")

# Using methods
s1.display()
s2.display()


# 7.1.1.6	Multiple Objects & Independence

# Each object stores its own copy of data. 
# Changing one object does not affect others.

class Car:
    def __init__(self, brand, model):
        self.brand = brand
        self.model = model
    
    def show(self):
        print(f"Car: {self.brand} {self.model}")

# Objects
c1 = Car("Toyota", "Corolla")
c2 = Car("Honda", "Elevate")

c1.show()
c2.show()

# Modify one object
c1.model = "Camry"
c1.show()
c2.show()

# Objects are independent entities created from the same class.



# 7.1.1.7	Special Methods & __str__

class Book:
    def __init__(self, title, author):
        self.title = title
        self.author = author
    
    def __str__(self):
        return f"'{self.title}' by {self.author}"

b1 = Book("Gitanjali", "Rabindranath Tagore")
print(b1)   # calls __str__()

