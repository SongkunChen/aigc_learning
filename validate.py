#!/usr/bin/env python3
"""
Code validation script - checks for common issues without running the code.
This can be run without installing dependencies.
"""

import ast
import os
import sys


def check_python_file(filepath):
    """Check if a Python file has valid syntax."""
    try:
        with open(filepath, 'r') as f:
            code = f.read()
        ast.parse(code)
        return True, "OK"
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    except Exception as e:
        return False, f"Error: {e}"


def check_file_structure():
    """Verify required files and directories exist."""
    required_files = [
        'train.py',
        'generate.py',
        'demo.py',
        'test_vae.py',
        'requirements.txt',
        'README.md',
        'VAE_README.md',
        'QUICK_REFERENCE.md',
        'config.ini',
        '.gitignore',
        'vae/__init__.py',
        'vae/models/__init__.py',
        'vae/models/vae_model.py',
        'vae/utils/__init__.py',
        'vae/utils/visualization.py',
    ]
    
    required_dirs = [
        'vae',
        'vae/models',
        'vae/utils',
        'data',
        'checkpoints',
        'outputs',
    ]
    
    print("Checking file structure...")
    all_good = True
    
    for filepath in required_files:
        if os.path.exists(filepath):
            print(f"  ✓ {filepath}")
        else:
            print(f"  ✗ {filepath} - MISSING")
            all_good = False
    
    for dirpath in required_dirs:
        if os.path.isdir(dirpath):
            print(f"  ✓ {dirpath}/")
        else:
            print(f"  ✗ {dirpath}/ - MISSING")
            all_good = False
    
    return all_good


def check_python_syntax():
    """Check Python syntax for all files."""
    python_files = [
        'train.py',
        'generate.py',
        'demo.py',
        'test_vae.py',
        'vae/__init__.py',
        'vae/models/__init__.py',
        'vae/models/vae_model.py',
        'vae/utils/__init__.py',
        'vae/utils/visualization.py',
    ]
    
    print("\nChecking Python syntax...")
    all_good = True
    
    for filepath in python_files:
        if os.path.exists(filepath):
            valid, msg = check_python_file(filepath)
            if valid:
                print(f"  ✓ {filepath}")
            else:
                print(f"  ✗ {filepath} - {msg}")
                all_good = False
        else:
            print(f"  ⊘ {filepath} - Not found")
            all_good = False
    
    return all_good


def check_imports():
    """Check that key imports are present in files."""
    print("\nChecking key imports...")
    
    checks = [
        ('vae/models/vae_model.py', ['torch', 'torch.nn']),
        ('train.py', ['torch', 'torchvision']),
        ('generate.py', ['torch', 'numpy']),
    ]
    
    all_good = True
    
    for filepath, required_imports in checks:
        if not os.path.exists(filepath):
            print(f"  ⊘ {filepath} - Not found")
            continue
        
        with open(filepath, 'r') as f:
            content = f.read()
        
        missing = []
        for imp in required_imports:
            # Check both 'import X' and 'from X import'
            if f'import {imp}' not in content and f'from {imp}' not in content:
                missing.append(imp)
        
        if not missing:
            print(f"  ✓ {filepath}")
        else:
            print(f"  ✗ {filepath} - Missing imports: {', '.join(missing)}")
            all_good = False
    
    return all_good


def check_documentation():
    """Check that documentation files have content."""
    print("\nChecking documentation...")
    
    docs = [
        ('README.md', 1000),
        ('VAE_README.md', 5000),
        ('QUICK_REFERENCE.md', 2000),
    ]
    
    all_good = True
    
    for filepath, min_size in docs:
        if not os.path.exists(filepath):
            print(f"  ✗ {filepath} - Not found")
            all_good = False
            continue
        
        size = os.path.getsize(filepath)
        if size >= min_size:
            print(f"  ✓ {filepath} ({size} bytes)")
        else:
            print(f"  ⚠ {filepath} ({size} bytes, expected >{min_size})")
    
    return all_good


def check_requirements():
    """Check requirements.txt has necessary packages."""
    print("\nChecking requirements.txt...")
    
    required_packages = [
        'torch',
        'torchvision',
        'numpy',
        'matplotlib',
        'tqdm',
    ]
    
    if not os.path.exists('requirements.txt'):
        print("  ✗ requirements.txt not found")
        return False
    
    with open('requirements.txt', 'r') as f:
        content = f.read()
    
    all_good = True
    for package in required_packages:
        if package in content:
            print(f"  ✓ {package}")
        else:
            print(f"  ✗ {package} - Missing")
            all_good = False
    
    return all_good


def main():
    """Run all validation checks."""
    print("="*60)
    print("VAE Framework Validation")
    print("="*60)
    print()
    
    results = []
    
    results.append(("File structure", check_file_structure()))
    results.append(("Python syntax", check_python_syntax()))
    results.append(("Imports", check_imports()))
    results.append(("Documentation", check_documentation()))
    results.append(("Requirements", check_requirements()))
    
    print("\n" + "="*60)
    print("Validation Results")
    print("="*60)
    
    all_passed = True
    for check_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check_name:20s}: {status}")
        if not passed:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n🎉 All validation checks passed!")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run quick demo: python demo.py")
        print("3. Run full training: python train.py")
        return 0
    else:
        print("\n⚠ Some validation checks failed")
        print("Please review the issues above")
        return 1


if __name__ == '__main__':
    sys.exit(main())
