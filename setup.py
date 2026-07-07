from setuptools import setup, find_namespace_packages
from pathlib import Path

cwd = Path(__file__).parent
long_description = (cwd / "README.md").read_text()

setup(
    name="watertap-wec-ro",
    version="0.1.0",
    packages=find_namespace_packages(where="src"),
    package_dir={"": "src"},
    author="WaterTAP-WEC-RO contributors",
    python_requires=">=3.9",
    install_requires=[
        "watertap==1.4.0",
        "idaes_pse==2.8.0",
        "pyomo>=6.6.1,<6.9.3",
        "numpy",
        "pandas",
        "pint<0.25",
    ],
    extras_require={
        "wec": [
            "wecopttool",
            "capytaine",
            "jax",
        ],
        "dev": [
            "pytest",
            "pytest-cov",
            "black==24.3.0",
        ],
    },
    package_data={
        "": [
            "*.json",
            "*.pkl",
            "*.csv",
            "*.nc",
        ],
    },
)
