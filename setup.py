from setuptools import find_packages, setup

setup(
    name="esailor_gym",
    version="1.0.0",
    description=(
        "Hierarchical Reinforcement Control (HR-C) environments, controllers, "
        "and benchmark scripts for autonomous sailboat navigation in Yara OVE."
    ),
    author="André P. D. Araújo",
    author_email="andrepda@id.uff.br",
    url="https://github.com/andrepaulodantas/hrc-autonomous-sailboat",
    license="Apache-2.0",
    package_dir={"": "esailor"},
    packages=find_packages(where="esailor", include=["esailor_gym", "esailor_gym.*"]),
    python_requires=">=3.7",
    install_requires=[
        "numpy",
        "pandas",
        "matplotlib",
        "scipy",
        "gymnasium",
        "stable-baselines3",
        "simple-pid",
    ],
)
