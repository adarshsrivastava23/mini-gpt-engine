from setuptools import setup, find_packages

setup(
    name="mini_gpt_engine",
    version="0.0.1",
    packages=find_packages(exclude=("tests", "data")),
    install_requires=[
        "torch",
        "numpy",
    ],
)
