#!/usr/bin/env python3

from setuptools import setup, find_packages, Extension
import os
import sys

if sys.version_info < (3, 9):
    raise RuntimeError("MCFF requires Python 3.9 or higher")

def read_long_description():
    try:
        with open("README.md", "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return "Multi-modal Cognitive Fusion Framework for Few-Shot Catalyst Design"

def read_requirements():
    try:
        with open("requirements.txt", "r", encoding="utf-8") as fh:
            requirements = []
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    requirements.append(line)
            return requirements
    except FileNotFoundError:
        return []

PACKAGE_NAME = "tabpfn_mcff"
VERSION = "1.0.0"
AUTHOR = "MCFF Research Team"
AUTHOR_EMAIL = "mcff-research@example.com"
DESCRIPTION = "Multi-modal Cognitive Fusion Framework for Few-Shot Catalyst Design"
URL = "https://github.com/demaxiya567/TabPFN-MCFF"
LICENSE = "Apache-2.0"

CLASSIFIERS = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Science/Research",    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Scientific/Engineering :: Chemistry",
    "Topic :: Scientific/Engineering :: Information Analysis",
]

KEYWORDS = [
    "machine learning",
    "few-shot learning",
    "catalyst design",
    "large language models",
    "multi-modal fusion",
    "bayesian optimization",
    "scientific computing",
    "materials science",
    "chemical informatics",
    "tabular learning"
]

ENTRY_POINTS = {
    "console_scripts": [
        "mcff-predict=main:cli_predict",
        "mcff-optimize=main:cli_optimize",
        "mcff-analyze=main:cli_analyze",
        "mcff-cra=main:cli_cra",
        "mcff-fsa=main:cli_fsa",
    ],
}

PACKAGE_DATA = {
    "mcff": [
        "data/*.xlsx",
        "data/*.csv",
        "configs/*.yaml",
        "templates/*.txt",
    ]
}

INCLUDE_PACKAGE_DATA = True

C_EXTENSIONS = [
    Extension(
        "_mcff_core",
        sources=["_mcff_core.c"],
    ),
]

setup(
    name=PACKAGE_NAME,
    version=VERSION,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    description=DESCRIPTION,
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    url=URL,
    license=LICENSE,
    packages=find_packages(exclude=["tests*", "docs*", "examples*"]),
    classifiers=CLASSIFIERS,
    keywords=" ".join(KEYWORDS),
    python_requires=">=3.9",
    install_requires=read_requirements(),
    entry_points=ENTRY_POINTS,
    package_data=PACKAGE_DATA,
    include_package_data=INCLUDE_PACKAGE_DATA,
    zip_safe=False,
    
    py_modules=[
        "main",
        "data_processor",
        "few_shot_learner",
        "llm_integration",
        "evaluator",
        "Graphrag",
        "multi_objective_optimizer",
        "traditional_ml",
        "dspy_optimizer",
        "sisso",
        "_c_loader",
    ],

    ext_modules=C_EXTENSIONS,
    
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "jupyter": [
            "jupyter>=1.0.0",
            "ipykernel>=6.25.0",
            "ipywidgets>=8.1.0",
        ],
        "chem": [
            "rdkit>=2023.3.1",
            "mordred>=1.2.0",
        ],
        "monitoring": [
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
        ],
        "all": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "jupyter>=1.0.0",
            "ipykernel>=6.25.0",
            "ipywidgets>=8.1.0",
            "rdkit>=2023.3.1",
            "mordred>=1.2.0",
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
        ]
    },
    
    project_urls={
        "Source": "https://github.com/demaxiya567/TabPFN-MCFF",
     "Tracker": "https://github.com/demaxiya567/TabPFN-MCFF/issues",
    },
    
    platforms=["any"],
    maintainer=AUTHOR,
    maintainer_email=AUTHOR_EMAIL,
)

print("Basic environment validation completed.") 