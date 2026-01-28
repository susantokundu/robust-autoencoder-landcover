# -*- coding: utf-8 -*-
"""
Created on Sat May 31 12:40:58 2025

@author: Ami
"""

import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF
import numpy as np

# Prepare data for the performance distribution chart
performance_ranges = ['85% and above', '70% to 84%', '60% to 69%', '50% to 59%', 'Below 50% / Absent']
num_students = [4, 6, 6, 5, 4]
percent_students = [16, 24, 24, 20, 16]

# Create a pie chart for performance distribution
fig, ax = plt.subplots(figsize=(7,7))
colors = ['#4CAF50', '#2196F3', '#FFC107', '#FF5722', '#9E9E9E']
ax.pie(num_students, labels=performance_ranges, autopct='%1.1f%%', startangle=140, colors=colors, textprops={'fontsize':12})
ax.set_title('Class Performance Distribution', fontsize=16)
plt.savefig("/mnt/data/performance_distribution_pie.png")
plt.close()

# Create a bar chart for number of students per performance range
fig, ax = plt.subplots(figsize=(8,5))
bars = ax.bar(performance_ranges, num_students, color=colors)
ax.set_ylabel('Number of Students', fontsize=12)
ax.set_title('Number of Students by Performance Range', fontsize=16)
ax.set_ylim(0, max(num_students)+2)
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 0.2, yval, ha='center', fontsize=12)
plt.savefig("/mnt/data/performance_distribution_bar.png")
plt.close()

# Prepare text content for the PDF report
report_title = "Class Performance Analysis Report"
report_date = "31 May 2025"
course_name = "Internal Assessments Overview"
prepared_by = "[Your Name/Department]"

summary_text = """
This report analyzes the internal assessment data of 25 students across multiple evaluation components including unit tests, group activities, projects, class assessments (theory and practical), lab journals, demos, and viva. The goal is to identify performance trends, highlight strengths and weaknesses on an individual level, and provide recommendations to improve overall class outcomes.
"""

performance_distribution_text = """
Class Performance Distribution:
- 85% and above: 4 students (16%)
- 70% to 84%: 6 students (24%)
- 60% to 69%: 6 students (24%)
- 50% to 59%: 5 students (20%)
- Below 50% / Absent: 4 students (16%)

Approximately 40% of students scored above 70%, while 36% are below 60% or absent.
"""

recommendations_text = """
Recommendations:
1. Conduct focused remedial classes for students scoring below 60%.
2. Improve participation in group activities and projects via collaboration workshops.
3. Monitor students with multiple absences and develop re-engagement plans.
4. Encourage top performers to mentor peers and lead study groups.
5. Verify and correct incomplete or inconsistent data.
6. Provide frequent personalized feedback on strengths and weaknesses.
7. Balance theory, practical, and project work to improve overall learning.
"""

# Student performance summary (shortened for PDF to save space)
student_summary = [
    ("AB01", "60%", "Project-2, CA-2 Theory", "Missing Project-1, GR Activity 2", "Follow up on group tasks"),
    ("AB02", "53%", "Moderate unit tests", "Missing GR Activity 2, Project-2", "Schedule remedial sessions"),
    ("AB03", "70%", "Project-2, CA-2", "Missing GR Activity 2", "Encourage group participation"),
    ("AB04", "Absent", "-", "No assessments recorded", "Immediate counseling"),
    ("AB05", "60%", "Core projects & CA completed", "Low lab journal scores", "Promote participation"),
    ("AB07", "83%", "Strong CA and viva", "Missing Project-1", "Follow up pending submissions"),
    ("AB09", "80%", "Consistent high scores", "None", "Encourage continued performance"),
    ("AB10", "90%", "Excellent across all", "None", "Consider for mentoring/awards"),
    ("AB12", "90%", "Excellent consistency", "None", "Encourage leadership"),
    ("AB16", "83%", "Consistent strong performer", "None", "Maintain performance"),
    ("AB17", "87%", "High overall scores", "Early unit test dip", "Encourage steady preparation"),
    ("AB18", "53%", "Some GR & unit tests", "Missing projects & journals", "Promote complete participation"),
    ("AB19", "73%", "Strong practicals & journals", "Lower theory marks", "Recommend revision"),
    ("AB20", "53%", "Viva only", "Missing theory & projects", "Structured support"),
    ("AB21", "63%", "Journals & viva", "Missing GR & projects", "Increase task tracking"),
    ("AB24", "80%", "Practical & demo strong", "Weak early units", "Suggest more theory focus"),
    ("AB25", "83%", "Strong all-round", "Slight GR gap", "Promote peer mentoring"),
]

# Create PDF using FPDF
class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, report_title, 0, 1, 'C')
        self.set_font('Arial', '', 12)
        self.cell(0, 10, f"Course: {course_name} | Date: {report_date}", 0, 1, 'C')
        self.ln(5)
    
    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')
    
    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_text_color(0, 0, 128)
        self.cell(0, 10, title, 0, 1, 'L')
        self.set_text_color(0, 0, 0)
        self.ln(3)
    
    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 8, body)
        self.ln(5)
    
    def student_summary_table(self, data):
        self.set_font('Arial', 'B', 11)
        col_widths = [25, 15, 50, 50, 40]
        headers = ["Student ID", "Overall %", "Key Strengths", "Areas for Improvement", "Suggested Action"]
        for i, header in enumerate(headers):
            self.cell(col_widths[i], 10, header, 1, 0, 'C')
        self.ln()
        self.set_font('Arial', '', 10)
        for row in data:
            for i, item in enumerate(row):
                self.cell(col_widths[i], 10, str(item), 1)
            self.ln()

pdf = PDFReport()
pdf.add_page()

# Add Introduction
pdf.chapter_title("1. Introduction")
pdf.chapter_body(summary_text)

# Add Performance Distribution with Pie Chart
pdf.chapter_title("2. Performance Distribution")
pdf.chapter_body(performance_distribution_text)
pdf.image("/mnt/data/performance_distribution_pie.png", w=150)
pdf.ln(10)
pdf.image("/mnt/data/performance_distribution_bar.png", w=150)
pdf.ln(10)

# Add Student Performance Summary
pdf.chapter_title("3. Individual Student Performance Summary (Selected)")
pdf.student_summary_table(student_summary)

# Add Recommendations
pdf.chapter_title("4. Recommendations for Improvement")
pdf.chapter_body(recommendations_text)

# Add Conclusion
pdf.chapter_title("5. Conclusion")
pdf.chapter_body("This analysis highlights varied student performance with clear strengths and areas for targeted improvement. Implementing the above recommendations will help improve academic outcomes and overall student engagement.")

# Save PDF
pdf_path = "/mnt/data/Class_Performance_Analysis_Report.pdf"
pdf.output(pdf_path)

pdf_path
