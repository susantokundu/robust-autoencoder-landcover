# -*- coding: utf-8 -*-
"""
Created on Thu May 22 19:38:09 2025

@author: Ami
"""
'''
Test and validate SSL setup, plugin compatibility,
QGIS Python environment
resolving issues with the SCP plugin (which needs working ssl support).
'''

import sys
import os
import importlib.util

print("🔎 Checking Python environment...")
print(f"Python Executable: {sys.executable}")
print(f"Python Version: {sys.version}\n")

print("📁 Checking essential DLLs in Python directory...")
python_dir = os.path.dirname(sys.executable)
dlls = ["libssl-1_1-x64.dll", "libcrypto-1_1-x64.dll"]
missing_dlls = []

for dll in dlls:
    path = os.path.join(python_dir, dll)
    if os.path.exists(path):
        print(f"✅ {dll} found in {python_dir}")
    else:
        print(f"❌ {dll} NOT found in {python_dir}")
        missing_dlls.append(dll)

print("\n🔐 Attempting to import ssl and print OpenSSL version...")
try:
    import ssl
    print(f"✅ ssl module imported successfully.")
    print(f"🔐 OpenSSL Version: {ssl.OPENSSL_VERSION}")
except ImportError as e:
    print("❌ Failed to import `ssl` module.")
    print(e)
except Exception as e:
    print("⚠️ Unexpected error during ssl import.")
    print(e)

print("\n🧩 Checking if SCP plugin is installed...")
scp_path = os.path.join(os.path.expanduser("~"), ".qgis3", "python", "plugins", "semi_automatic_classification")

if os.path.exists(scp_path):
    print(f"✅ SCP plugin folder found: {scp_path}")
    init_file = os.path.join(scp_path, "__init__.py")
    if os.path.exists(init_file):
        spec = importlib.util.spec_from_file_location("semi_automatic_classification", init_file)
        scp_module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(scp_module)
            print("✅ SCP plugin loaded without error.")
        except Exception as e:
            print("❌ SCP plugin failed to load.")
            print(e)
    else:
        print("❌ __init__.py not found in plugin folder.")
else:
    print("❌ SCP plugin folder not found.")

print("\n✅ Test completed.")
