"""
Setup script for Chinese Summarizer Project
"""

from setuptools import setup, find_packages
import os

# 读取README
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

# 读取requirements
def read_requirements():
    req_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    if os.path.exists(req_path):
        with open(req_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return []

setup(
    name="chinese-summarizer",
    version="1.0.0",
    author="AI Assistant",
    author_email="",
    description="中文文本摘要生成器，基于BART模型",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-repo/chinese-summarizer-project",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    include_package_data=True,
    package_data={
        'chinese_summarizer': ['models/**/*'],
    },
    entry_points={
        'console_scripts': [
            'chinese-summarizer=chinese_summarizer.__main__:main',
        ],
    },
    keywords="nlp text-summarization chinese bart transformers",
)